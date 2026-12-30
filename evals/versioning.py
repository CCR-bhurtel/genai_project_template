"""Glue between the eval runner and the eval registry (dataset versions, run history, config
snapshots, baselines). Works fully offline with the SQLite store (``evals/store/evals.db``)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import uuid
from typing import Any

from evals.harness import DATASET_FILES, DATASETS, PINNED, ROOT
from genai_platform.application.evals.registry import EvalRegistry, parse_jsonl
from genai_platform.bootstrap.settings import Settings, load_raw_config
from genai_platform.domain.models.evals import EvalRun
from genai_platform.domain.ports.clock import SystemClock
from genai_platform.domain.ports.evals import EvalStorePort


def open_store(settings: Settings, path: str | None = None) -> EvalStorePort:
    """SQLite by default (offline); Postgres when ``adapters.eval_store=postgres`` and reachable."""
    if settings.adapters.eval_store == "memory":
        from genai_platform.adapters.outbound.evals.memory import InMemoryEvalStore

        return InMemoryEvalStore()
    from genai_platform.adapters.outbound.evals.sqlite import SqliteEvalStore

    target = path or os.environ.get("GENAI_EVAL_STORE") or str(ROOT / settings.evals.store_path)
    return SqliteEvalStore(target)


def registry(store: EvalStorePort) -> EvalRegistry:
    return EvalRegistry(store, clock=SystemClock())


def git_sha() -> str | None:
    sha = os.environ.get("GITHUB_SHA") or os.environ.get("GIT_SHA")
    if sha:
        return sha[:40]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


async def sync_files(reg: EvalRegistry, *, actor: str = "ci") -> dict[str, int]:
    """Files are the GitOps source: import each as a version (no-op when unchanged) and move
    ``current`` to it. Returns name -> version."""
    out: dict[str, int] = {}
    for filename, (name, kind) in DATASET_FILES.items():
        path = DATASETS / filename
        if not path.exists():
            continue
        v = await reg.import_rows(
            name, parse_jsonl(path.read_text()), kind=kind, notes=f"synced from {filename}", actor=actor
        )
        out[name] = v.version
    return out


async def pin_from_store(reg: EvalRegistry, pins: dict[str, int] | None = None) -> dict[str, int]:
    """Use stored versions (``current`` label, or explicit pins) instead of the files."""
    used: dict[str, int] = {}
    for filename, (name, _kind) in DATASET_FILES.items():
        try:
            version, rows = await reg.rows(name, version=(pins or {}).get(name))
        except Exception:
            continue  # not in the store: fall back to the file
        PINNED[filename] = rows
        used[name] = version
    return used


async def record(
    reg: EvalRegistry,
    *,
    settings: Settings,
    env: str | None,
    label: str,
    suites: list[str],
    results: dict[str, dict[str, Any]],
    checks: list[dict[str, Any]],
    passed: bool,
    dataset_versions: dict[str, int],
) -> EvalRun:
    raw = load_raw_config(env=env)
    snap = await reg.snapshot_config(raw, environment=settings.app.environment, actor=label, git_sha=git_sha())
    prompts = settings.prompts.definitions
    # Content hash of each configured prompt (stable across processes, unlike hash()).
    prompt_refs = tuple(
        sorted(f"{n}#{hashlib.sha256(d.template.encode()).hexdigest()[:10]}" for n, d in prompts.items())
    )
    run = EvalRun(
        run_id=uuid.uuid4().hex,
        created_at=SystemClock().now(),
        environment=settings.app.environment,
        label=label,
        suites=tuple(suites),
        passed=passed,
        metrics={
            k: {m: float(v) for m, v in r.get("metrics", {}).items() if isinstance(v, int | float)}
            for k, r in results.items()
        },
        checks=checks,
        dataset_versions=dataset_versions,
        prompt_refs=prompt_refs,
        config_snapshot_id=snap.snapshot_id,
        git_sha=snap.git_sha,
        report={k: {"cases": r.get("cases", [])} for k, r in results.items()},
    )
    return await reg.record_run(run)
