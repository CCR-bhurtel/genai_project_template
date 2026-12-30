"""``genai-eval``: manage eval datasets, run history and config snapshots (works offline).

Datasets (versioned by content; ``current`` is a movable label)
    genai-eval datasets list
    genai-eval datasets import rag_golden path.jsonl --kind rag [--notes "..."] [--no-label]
    genai-eval datasets show rag_golden [--version 3]
    genai-eval datasets diff rag_golden 2 3
    genai-eval datasets promote rag_golden 3          # move "current" to v3
    genai-eval datasets rollback rag_golden           # move "current" to the previous version
    genai-eval datasets export rag_golden [--version 2] > rag_golden.jsonl
    genai-eval datasets from-feedback --file fb.jsonl  # curated rows from /v1/feedback/eval-candidates

Runs
    genai-eval runs list [--label ci] [--limit 20]
    genai-eval runs show <run_id>
    genai-eval runs compare <base_run_id> <head_run_id>   # metric deltas + per-case regressions
    genai-eval runs baseline --label ci

Config (snapshots are taken automatically with every recorded run)
    genai-eval config snapshot [--env staging] [--note "..."]
    genai-eval config list [--env staging]
    genai-eval config diff <snapshot_a> <snapshot_b>
    genai-eval config rollback <snapshot_id> [--env staging]  # writes configs/overrides/<env>.yaml
    genai-eval config clear [--env staging]                   # removes the override (undo rollback)

Every command accepts ``--store PATH`` (SQLite, default evals/store/evals.db) and ``--env``.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from evals import versioning
from evals.harness import ROOT, eval_settings
from genai_platform.application.evals.registry import EvalRegistry, flatten, parse_jsonl
from genai_platform.bootstrap.settings import default_config_dir, load_raw_config


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _unflatten(flat: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dotted, value in flat.items():
        node = out
        *parents, leaf = dotted.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return out


async def datasets(reg: EvalRegistry, a: argparse.Namespace) -> int:
    store = reg.store
    if a.action == "list":
        for name in await store.dataset_names():
            labels = {lab.label: lab.version for lab in await store.dataset_labels(name)}
            versions = await store.dataset_versions(name)
            last = versions[-1]
            print(
                f"{name:<24} versions={len(versions):<3} latest=v{last.version} rows={last.row_count:<5} labels={labels}"
            )
    elif a.action == "import":
        text = Path(a.path).read_text()
        v = await reg.import_rows(
            a.name,
            parse_jsonl(text),
            kind=a.kind,
            notes=a.notes,
            actor=a.actor,
            label=None if a.no_label else "current",
        )
        print(
            f"{a.name}@v{v.version} ({v.row_count} rows, {v.content_hash[:12]})" + ("" if a.no_label else " -> current")
        )
    elif a.action == "show":
        version, rows = await reg.rows(a.name, version=a.version)
        meta = next(v for v in await store.dataset_versions(a.name) if v.version == version)
        _print({"version": meta.model_dump(mode="json"), "first_rows": rows[:5]})
    elif a.action == "diff":
        _print(dataclasses.asdict(await reg.diff(a.name, int(a.a), int(a.b))))
    elif a.action == "promote":
        await reg.promote(a.name, int(a.a), actor=a.actor)
        print(f"{a.name}: current -> v{a.a}")
    elif a.action == "rollback":
        v = await reg.rollback(a.name, actor=a.actor)
        print(f"{a.name}: current -> v{v}")
    elif a.action == "export":
        _, rows = await reg.rows(a.name, version=a.version)
        for r in rows:
            print(json.dumps(r))
    elif a.action == "from-feedback":
        rows = parse_jsonl(Path(a.path).read_text())
        version, existing = await reg.rows("rag_golden")
        known = {r.get("case_id") for r in existing}
        merged = existing + [r for r in rows if r.get("case_id") not in known]
        v = await reg.import_rows(
            "rag_golden",
            merged,
            kind="rag",
            notes=f"+{len(merged) - len(existing)} from feedback (base v{version})",
            actor=a.actor,
        )
        print(f"rag_golden@v{v.version}: {len(merged) - len(existing)} new cases")
    return 0


async def runs(reg: EvalRegistry, a: argparse.Namespace) -> int:
    store = reg.store
    if a.action == "list":
        for r in await store.list_runs(label=a.label, limit=a.limit):
            status = "PASS" if r.passed else "FAIL"
            ds = ",".join(f"{k}@{v}" for k, v in sorted(r.dataset_versions.items()))
            print(
                f"{r.run_id[:12]}  {r.created_at:%Y-%m-%d %H:%M}  {status}  {r.label:<8} {(r.git_sha or '')[:8]:<8} {ds}"
            )
    elif a.action == "show":
        run = await store.get_run(_full_id(await store.list_runs(limit=500), a.ids[0]))
        _print(run.model_dump(mode="json", exclude={"report"}) if run else {"error": "not found"})
    elif a.action == "compare":
        all_runs = await store.list_runs(limit=500)
        cmp = await reg.compare(_full_id(all_runs, a.ids[0]), _full_id(all_runs, a.ids[1]))
        _print(dataclasses.asdict(cmp))
        return 1 if cmp.regressions or cmp.case_regressions else 0
    elif a.action == "baseline":
        b = await reg.baseline(a.label or "ci")
        _print(b.model_dump(mode="json", exclude={"report"}) if b else {"baseline": None})
    return 0


def _full_id(all_runs: list[Any], prefix: str) -> str:
    matches = [r.run_id for r in all_runs if r.run_id.startswith(prefix)]
    if len(matches) != 1:
        raise SystemExit(f"run id prefix {prefix!r} matches {len(matches)} runs")
    return matches[0]


async def config(reg: EvalRegistry, a: argparse.Namespace) -> int:
    env = a.env or "local"
    overrides = default_config_dir() / "overrides" / f"{env}.yaml"
    if a.action == "snapshot":
        snap = await reg.snapshot_config(
            load_raw_config(env=env), environment=env, actor=a.actor, note=a.note, git_sha=versioning.git_sha()
        )
        print(snap.snapshot_id)
    elif a.action == "list":
        for s in await reg.store.list_snapshots(environment=a.env, limit=50):
            print(
                f"{s.snapshot_id}  {s.created_at:%Y-%m-%d %H:%M}  {s.environment:<8} {(s.git_sha or '')[:8]:<8} {s.note}"
            )
    elif a.action == "diff":
        changes = await reg.diff_snapshots(a.ids[0], a.ids[1])
        for k, (old, new) in changes.items():
            print(f"{k}: {old!r} -> {new!r}")
    elif a.action == "rollback":
        snap = await reg.store.get_snapshot(a.ids[0])
        if snap is None:
            raise SystemExit("snapshot not found")
        current = flatten(load_raw_config(env=env, include_overrides=False))
        target = flatten(snap.content)
        changed = {k: v for k, v in target.items() if current.get(k) != v and not k.startswith("app.environment")}
        absent = sorted(k for k in current if k not in target and not k.startswith(("postgres.", "redis.")))
        overrides.parent.mkdir(parents=True, exist_ok=True)
        header = f"# Rollback to config snapshot {snap.snapshot_id} ({snap.created_at:%Y-%m-%d %H:%M}).\n# Remove this file (genai-eval config clear) to undo.\n"
        overrides.write_text(header + yaml.safe_dump(_unflatten(changed), sort_keys=True))
        print(f"wrote {overrides} ({len(changed)} keys)")
        if absent:
            print(
                f"note: {len(absent)} keys added since the snapshot are kept (cannot be expressed as an overlay): {absent[:8]}"
            )
        print("validate with: genai-platform validate-config --env " + env)
    elif a.action == "clear":
        if overrides.exists():
            overrides.unlink()
            print(f"removed {overrides}")
        else:
            print("no override active")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="genai-eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--env", default=None)
    p.add_argument("--store", default=None, help="SQLite path (default evals/store/evals.db)")
    p.add_argument("--actor", default="cli")
    sub = p.add_subparsers(dest="group", required=True)
    d = sub.add_parser("datasets")
    d.add_argument(
        "action", choices=["list", "import", "show", "diff", "promote", "rollback", "export", "from-feedback"]
    )
    d.add_argument("name", nargs="?")
    d.add_argument("a", nargs="?", help="path (import) | version (promote) | from-version (diff)")
    d.add_argument("b", nargs="?", help="to-version (diff)")
    d.add_argument("--kind", default="generic")
    d.add_argument("--notes", default="")
    d.add_argument("--version", type=int, default=None)
    d.add_argument("--no-label", action="store_true")
    d.add_argument("--path", default=None)
    r = sub.add_parser("runs")
    r.add_argument("action", choices=["list", "show", "compare", "baseline"])
    r.add_argument("ids", nargs="*")
    r.add_argument("--label", default=None)
    r.add_argument("--limit", type=int, default=20)
    c = sub.add_parser("config")
    c.add_argument("action", choices=["snapshot", "list", "diff", "rollback", "clear"])
    c.add_argument("ids", nargs="*")
    c.add_argument("--note", default="")
    a = p.parse_args(argv)
    if a.group == "datasets" and a.action == "import":
        a.path = a.a
    if a.group == "datasets" and a.action == "from-feedback" and not a.path:
        a.path = a.name

    async def run() -> int:
        reg = versioning.registry(versioning.open_store(eval_settings(a.env), a.store))
        handler = {"datasets": datasets, "runs": runs, "config": config}[a.group]
        return await handler(reg, a)

    return asyncio.run(run())


if __name__ == "__main__":
    _ = ROOT
    sys.exit(main())
