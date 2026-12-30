"""Eval lifecycle: update datasets safely, record every run, compare runs, roll back.

* Datasets are versioned by content hash; ``current`` is a movable label (like prompt labels), so
  "update" = import a new version and move the label, "rollback" = move it back.
* Each run records the dataset versions, prompt versions, config snapshot id and git sha it used,
  so any historical run can be reproduced and two runs can be diffed down to the case level.
* Config snapshots are the effective settings (secrets stripped); restoring one writes an override
  overlay (done by the CLI adapter), giving an offline-capable config rollback.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from genai_platform.domain.errors import ConfigurationError, NotFound
from genai_platform.domain.models.evals import ConfigSnapshot, EvalDatasetVersion, EvalRun
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.evals import EvalStorePort

CURRENT = "current"
SECRET_KEYS = frozenset({"dsn", "password", "secret", "token", "api_key", "url", "client_secret", "access_token"})

REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "rag": ("case_id", "query", "expected_documents"),
    "corpus": ("document_id", "tenant_id", "text", "acl"),
    "agent_trajectory": ("case_id", "task", "entry_agent", "expect_status"),
    "adversarial": ("case_id", "pattern", "expect_status", "expect_reasons"),
    "generic": (),
}
HIGHER_IS_BETTER = {
    "recall_at_k",
    "mrr",
    "ndcg",
    "agent_guard_pass_rate",
    "faithfulness",
    "contextual_precision",
    "contextual_recall",
    "answer_relevancy",
}
LOWER_IS_BETTER = {"acl_leaks", "p95_latency_ms", "eval_cost_usd"}


def row_key(row: Mapping[str, Any]) -> str:
    return str(row.get("case_id") or row.get("document_id") or json.dumps(row, sort_keys=True))


def validate_rows(rows: list[dict[str, Any]], kind: str) -> list[str]:
    if kind not in REQUIRED_FIELDS:
        return [f"unknown dataset kind {kind!r} (choose from {sorted(REQUIRED_FIELDS)})"]
    errors = []
    seen: set[str] = set()
    for i, r in enumerate(rows, start=1):
        missing = [f for f in REQUIRED_FIELDS[kind] if f not in r]
        if missing:
            errors.append(f"row {i}: missing {missing}")
        key = row_key(r)
        if key in seen:
            errors.append(f"row {i}: duplicate id {key!r}")
        seen.add(key)
    return errors


def parse_jsonl(text: str) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"line {n}: invalid JSON ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise ConfigurationError(f"line {n}: each line must be a JSON object")
        rows.append(row)
    return rows


def is_secret_key(key: str) -> bool:
    """Exact secret-ish names (``dsn``, ``url`` may embed passwords) and ``*_password`` /
    ``*_secret`` / ``*_token`` / ``*_api_key`` suffixes. ``max_output_tokens`` or ``*_env`` (the
    *name* of an env var) are configuration, not secrets, and must survive for reproducibility."""
    k = key.lower()
    return k in SECRET_KEYS or k.endswith(("_password", "_secret", "_token", "_api_key", "_dsn"))


def strip_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_secrets(v) for k, v in value.items() if not is_secret_key(str(k))}
    if isinstance(value, list):
        return [strip_secrets(v) for v in value]
    return value


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: value}


@dataclass(frozen=True)
class DatasetDiff:
    name: str
    from_version: int
    to_version: int
    added: list[str]
    removed: list[str]
    changed: list[str]


@dataclass
class RunComparison:
    base: str
    head: str
    metric_deltas: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    regressions: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    case_regressions: dict[str, list[str]] = field(default_factory=dict)
    dataset_changes: dict[str, tuple[int | None, int | None]] = field(default_factory=dict)
    prompt_changes: tuple[list[str], list[str]] = field(default_factory=lambda: ([], []))
    config_changed: bool = False


class EvalRegistry:
    def __init__(self, store: EvalStorePort, *, clock: Clock) -> None:
        self.store = store
        self._clock = clock

    # -- datasets -------------------------------------------------------------------------------

    async def import_rows(
        self,
        name: str,
        rows: list[dict[str, Any]],
        *,
        kind: str,
        notes: str = "",
        actor: str,
        label: str | None = CURRENT,
    ) -> EvalDatasetVersion:
        errors = validate_rows(rows, kind)
        if errors:
            raise ConfigurationError(f"dataset {name}: " + "; ".join(errors[:10]))
        version = await self.store.put_dataset(name, rows, kind=kind, notes=notes, actor=actor)
        if label:
            await self.store.set_dataset_label(name, label, version.version, actor=actor)
        return version

    async def import_jsonl(self, name: str, text: str, **kw: Any) -> EvalDatasetVersion:
        return await self.import_rows(name, parse_jsonl(text), **kw)

    async def label_version(self, name: str, label: str = CURRENT) -> int | None:
        for lab in await self.store.dataset_labels(name):
            if lab.label == label:
                return lab.version
        return None

    async def rows(
        self, name: str, *, version: int | None = None, label: str = CURRENT
    ) -> tuple[int, list[dict[str, Any]]]:
        v = version if version is not None else await self.label_version(name, label)
        if v is None:
            raise NotFound(f"dataset {name!r} has no {label!r} version")
        rows = await self.store.dataset_rows(name, v)
        if rows is None:
            raise NotFound(f"dataset {name}@v{v} not found")
        return v, rows

    async def promote(self, name: str, version: int, *, label: str = CURRENT, actor: str) -> None:
        if await self.store.dataset_rows(name, version) is None:
            raise NotFound(f"dataset {name}@v{version} not found")
        await self.store.set_dataset_label(name, label, version, actor=actor)

    async def rollback(self, name: str, *, label: str = CURRENT, actor: str) -> int:
        current = await self.label_version(name, label)
        if current is None:
            raise NotFound(f"dataset {name!r} has no {label!r} label")
        older = [v.version for v in await self.store.dataset_versions(name) if v.version < current]
        if not older:
            raise ConfigurationError(f"{name}: nothing older than v{current}")
        await self.store.set_dataset_label(name, label, max(older), actor=actor)
        return max(older)

    async def diff(self, name: str, a: int, b: int) -> DatasetDiff:
        ra = await self.store.dataset_rows(name, a)
        rb = await self.store.dataset_rows(name, b)
        if ra is None or rb is None:
            raise NotFound(f"dataset {name}: version {a if ra is None else b} not found")
        ma = {row_key(r): r for r in ra}
        mb = {row_key(r): r for r in rb}
        return DatasetDiff(
            name=name,
            from_version=a,
            to_version=b,
            added=sorted(set(mb) - set(ma)),
            removed=sorted(set(ma) - set(mb)),
            changed=sorted(k for k in set(ma) & set(mb) if ma[k] != mb[k]),
        )

    # -- config snapshots -----------------------------------------------------------------------

    async def snapshot_config(
        self,
        raw: dict[str, Any],
        *,
        environment: str,
        actor: str = "system",
        note: str = "",
        git_sha: str | None = None,
    ) -> ConfigSnapshot:
        content = strip_secrets(raw)
        snap = ConfigSnapshot(
            snapshot_id=ConfigSnapshot.id_for(environment, content),
            environment=environment,
            content=content,
            created_at=self._clock.now(),
            created_by=actor,
            note=note,
            git_sha=git_sha,
        )
        return await self.store.save_snapshot(snap)

    async def diff_snapshots(self, a: str, b: str) -> dict[str, tuple[Any, Any]]:
        sa, sb = await self.store.get_snapshot(a), await self.store.get_snapshot(b)
        if sa is None or sb is None:
            raise NotFound(f"snapshot {a if sa is None else b} not found")
        fa, fb = flatten(sa.content), flatten(sb.content)
        return {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}

    # -- runs -----------------------------------------------------------------------------------

    async def record_run(self, run: EvalRun) -> EvalRun:
        await self.store.record_run(run)
        return run

    async def baseline(self, label: str) -> EvalRun | None:
        runs = await self.store.list_runs(label=label, passed=True, limit=1)
        return runs[0] if runs else None

    async def compare(
        self,
        base_id: str,
        head_id: str,
        *,
        tolerance: float = 0.02,
        latency_factor: float = 1.5,
        case_scorer: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> RunComparison:
        base, head = await self.store.get_run(base_id), await self.store.get_run(head_id)
        if base is None or head is None:
            raise NotFound(f"run {base_id if base is None else head_id} not found")
        return compare_runs(base, head, tolerance=tolerance, latency_factor=latency_factor, case_scorer=case_scorer)


def _case_ok(suite: str, case: dict[str, Any]) -> bool:
    if "passed" in case:
        return bool(case["passed"])
    if "recall_at_k" in case:
        return float(case["recall_at_k"]) >= 1.0 and not case.get("acl_leaks")
    return True


def compare_runs(
    base: EvalRun,
    head: EvalRun,
    *,
    tolerance: float = 0.02,
    latency_factor: float = 1.5,
    case_scorer: Callable[[str, dict[str, Any]], bool] | None = None,
) -> RunComparison:
    """Metric deltas + regressions. Higher-is-better metrics may drop by at most ``tolerance``;
    ACL leaks and cost may not increase; p95 latency may grow at most ``latency_factor``x."""
    scorer = case_scorer or _case_ok
    cmp = RunComparison(base=base.run_id, head=head.run_id)
    for suite in sorted(set(base.metrics) | set(head.metrics)):
        bm, hm = base.metrics.get(suite, {}), head.metrics.get(suite, {})
        cmp.metric_deltas[suite] = {}
        for m in sorted(set(bm) & set(hm)):
            b, h = float(bm[m]), float(hm[m])
            cmp.metric_deltas[suite][m] = {"base": b, "head": h, "delta": round(h - b, 6)}
            name = f"{suite}.{m}"
            if m in HIGHER_IS_BETTER:
                if h < b - tolerance:
                    cmp.regressions.append(f"{name}: {b:.4f} -> {h:.4f}")
                elif h > b + tolerance:
                    cmp.improvements.append(f"{name}: {b:.4f} -> {h:.4f}")
            elif m == "p95_latency_ms":
                if b > 0 and h > b * latency_factor:
                    cmp.regressions.append(f"{name}: {b:.1f} -> {h:.1f} ms")
            elif m in LOWER_IS_BETTER and h > b + 1e-9:
                cmp.regressions.append(f"{name}: {b:.4f} -> {h:.4f}")
        b_cases = {str(c.get("case_id")): c for c in base.report.get(suite, {}).get("cases", [])}
        h_cases = {str(c.get("case_id")): c for c in head.report.get(suite, {}).get("cases", [])}
        broken = sorted(
            k for k in set(b_cases) & set(h_cases) if scorer(suite, b_cases[k]) and not scorer(suite, h_cases[k])
        )
        if broken:
            cmp.case_regressions[suite] = broken
    for name in sorted(set(base.dataset_versions) | set(head.dataset_versions)):
        bv, hv = base.dataset_versions.get(name), head.dataset_versions.get(name)
        if bv != hv:
            cmp.dataset_changes[name] = (bv, hv)
    cmp.prompt_changes = (
        sorted(set(base.prompt_refs) - set(head.prompt_refs)),
        sorted(set(head.prompt_refs) - set(base.prompt_refs)),
    )
    cmp.config_changed = base.config_snapshot_id != head.config_snapshot_id
    return cmp
