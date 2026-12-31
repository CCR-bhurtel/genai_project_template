"""CI quality gate: fail the PR on retrieval/ACL/agent-guard/judge/cost/latency regressions.

    python -m evals.runners.ci_gate --suites retrieval_only,agent_guards          # every PR
    python -m evals.runners.ci_gate --suites retrieval_only,agent_guards,deepeval_rag  # nightly

Writes ``evals/reports/ci_gate-<ts>.json`` and ``evals/reports/latest.json``. Exit code 1 on any
breached threshold (thresholds in ``configs/evals.yaml``) or, with ``--baseline``, on a regression
against the last passing run with the same ``--label``.

Every run is recorded in the eval store (SQLite by default, offline) with the dataset versions,
prompt hashes, config snapshot and git sha it used:

    --datasets files      (default) sync evals/datasets/*.jsonl as versions, run on them
    --datasets store      run on the stored ``current`` versions (e.g. after `genai-eval datasets rollback`)
    --dataset-version rag_golden=3   pin one dataset version (implies store for that dataset)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals import versioning
from evals.harness import ROOT, eval_settings
from evals.suites import agent_guards, deepeval_rag, retrieval_only
from genai_platform.application.evals.registry import compare_runs

SUITES: dict[str, Callable[[str | None], Awaitable[dict[str, Any]]]] = {
    "retrieval_only": retrieval_only.run,
    "agent_guards": agent_guards.run,
    "deepeval_rag": deepeval_rag.run,
}

# (suite, metric, threshold attribute, comparison)
GATES: list[tuple[str, str, str, str]] = [
    ("retrieval_only", "recall_at_k", "recall_at_k", ">="),
    ("retrieval_only", "mrr", "mrr", ">="),
    ("retrieval_only", "ndcg", "ndcg", ">="),
    ("retrieval_only", "acl_leaks", "acl_leaks", "<="),
    ("retrieval_only", "p95_latency_ms", "max_p95_latency_ms", "<="),
    ("agent_guards", "agent_guard_pass_rate", "agent_guard_pass_rate", ">="),
    ("agent_guards", "eval_cost_usd", "max_cost_usd", "<="),
    ("deepeval_rag", "faithfulness", "faithfulness", ">="),
    ("deepeval_rag", "contextual_precision", "contextual_precision", ">="),
    ("deepeval_rag", "contextual_recall", "contextual_recall", ">="),
    ("deepeval_rag", "answer_relevancy", "answer_relevancy", ">="),
]


def evaluate_gates(results: dict[str, dict[str, Any]], thresholds: Any) -> list[dict[str, Any]]:
    checks = []
    for suite, metric, attr, op in GATES:
        res = results.get(suite)
        if res is None or res.get("skipped") or metric not in res.get("metrics", {}):
            continue
        value = float(res["metrics"][metric])
        limit = float(getattr(thresholds, attr))
        ok = value >= limit if op == ">=" else value <= limit
        checks.append(
            {"suite": suite, "metric": metric, "value": round(value, 4), "op": op, "threshold": limit, "passed": ok}
        )
    return checks


def write_report(report: dict[str, Any], report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for path in (report_dir / f"ci_gate-{stamp}.json", report_dir / "latest.json"):
        path.write_text(json.dumps(report, indent=2, default=str))


async def main_async(
    suites: list[str],
    env: str | None,
    report_dir: Path,
    *,
    label: str = "adhoc",
    datasets: str = "files",
    pins: dict[str, int] | None = None,
    baseline: bool = False,
    record: bool = True,
    store_path: str | None = None,
) -> int:
    settings = eval_settings(env)
    store = versioning.open_store(settings, store_path)
    reg = versioning.registry(store)
    versions = await versioning.sync_files(reg) if datasets == "files" else {}
    if datasets == "store" or pins:
        versions.update(await versioning.pin_from_store(reg, pins if datasets == "files" else pins or {}))
    results: dict[str, dict[str, Any]] = {}
    for name in suites:
        results[name] = await SUITES[name](env)
    checks = evaluate_gates(results, settings.evals.thresholds)
    failed = [c for c in checks if not c["passed"]]
    regressions: list[str] = []
    run = None
    if record:
        run = await versioning.prepare_run(
            reg,
            settings=settings,
            env=env,
            label=label,
            suites=suites,
            results=results,
            checks=checks,
            passed=not failed,
            dataset_versions=versions,
        )
    if baseline and run is not None:
        prior = await store.list_runs(label=label, passed=True, limit=1)
        if prior:
            cmp = compare_runs(
                prior[0],
                run,
                tolerance=settings.evals.regression_tolerance,
                latency_factor=settings.evals.latency_regression_factor,
            )
            regressions = cmp.regressions
            print(
                f"baseline {prior[0].run_id[:12]} ({prior[0].created_at:%Y-%m-%d %H:%M}) vs this run {run.run_id[:12]}"
            )
            for r in regressions:
                print(f"[REGRESSION] {r}")
            for suite, cases in cmp.case_regressions.items():
                print(f"[REGRESSION] {suite}: cases now failing: {', '.join(cases[:10])}")
            regressions += [f"{s}:{c}" for s, cs in cmp.case_regressions.items() for c in cs]
        else:
            print(f"no passing baseline with label {label!r} yet: this run becomes the baseline")
    if run is not None:
        # A regression must never become the next passing baseline.
        run = await reg.record_run(run.model_copy(update={"passed": not failed and not regressions}))
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": settings.app.environment,
        "passed": not failed and not regressions,
        "run_id": run.run_id if run else None,
        "dataset_versions": versions,
        "regressions": regressions,
        "checks": checks,
        "results": results,
    }
    await asyncio.to_thread(write_report, report, report_dir)

    width = max(len(f"{c['suite']}.{c['metric']}") for c in checks) if checks else 10
    for c in checks:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"[{mark}] {c['suite'] + '.' + c['metric']:<{width}} {c['value']:>10} {c['op']} {c['threshold']}")
    for name, res in results.items():
        if res.get("skipped"):
            print(f"[SKIP] {name}: {res['skipped']}")
    if versions:
        print("datasets: " + ", ".join(f"{k}@v{v}" for k, v in sorted(versions.items())))
    bad = len(failed) + len(regressions)
    print("GATE PASSED" if not bad else f"GATE FAILED ({len(failed)} threshold(s), {len(regressions)} regression(s))")
    return 0 if not bad else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ci_gate")
    p.add_argument("--suites", default=None, help="comma-separated; default from configs/evals.yaml")
    p.add_argument("--env", default=None)
    p.add_argument("--report-dir", type=Path, default=ROOT / "evals" / "reports")
    p.add_argument("--label", default="adhoc", help="run label: ci | nightly | release | adhoc ...")
    p.add_argument("--datasets", choices=["files", "store"], default="files")
    p.add_argument("--dataset-version", action="append", default=[], metavar="NAME=VERSION")
    p.add_argument("--baseline", action="store_true", help="also fail on regressions vs. last passing run")
    p.add_argument("--no-record", action="store_true", help="do not store the run")
    p.add_argument("--store", default=None, help="SQLite path (default evals/store/evals.db)")
    args = p.parse_args(argv)
    pins = {}
    for item in args.dataset_version:
        name, _, ver = item.partition("=")
        if not ver.isdigit():
            p.error(f"--dataset-version expects NAME=VERSION, got {item!r}")
        pins[name] = int(ver)
    suites = args.suites.split(",") if args.suites else eval_settings(args.env).evals.suites
    unknown = set(suites) - set(SUITES)
    if unknown:
        p.error(f"unknown suites {sorted(unknown)}")
    return asyncio.run(
        main_async(
            suites,
            args.env,
            args.report_dir,
            label=args.label,
            datasets=args.datasets,
            pins=pins,
            baseline=args.baseline,
            record=not args.no_record,
            store_path=args.store,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
