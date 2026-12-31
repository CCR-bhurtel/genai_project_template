"""Operator CLI.

genai-platform validate-config --env prod
genai-platform print-config --env staging            # secrets are masked
genai-platform migrate [upgrade|downgrade|current] [--revision head]
genai-platform load --file docs.jsonl                # bulk-ingest JSONL documents
genai-platform reindex [--tenant t] [--all]          # rebuild stale (or all) documents
genai-platform prompts list|show|publish|promote|rollback ...
genai-platform retention                             # retention + memory forgetting + approval expiry
genai-platform privacy export|erase --tenant t --subject u
genai-platform replay-dlq --limit 50
genai-platform reap
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from genai_platform.bootstrap import registry
from genai_platform.bootstrap.container import build_container
from genai_platform.bootstrap.settings import load_settings
from genai_platform.domain.models.rag import Document


def _validate(env: str | None) -> int:
    try:
        settings = load_settings(env=env)
    except (ValidationError, ValueError, FileNotFoundError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    errors = registry.validate(settings)
    if settings.is_production and any(t.provider == "fake" for t in settings.models.tiers.values()):
        print("WARNING: fake model tiers will block production startup", file=sys.stderr)
    for err in errors:
        print(f"INVALID: {err}", file=sys.stderr)
    if not errors:
        print(
            f"OK: environment={settings.app.environment} tiers={sorted(settings.models.tiers)} "
            f"tenants={sorted(settings.tenants)}"
        )
    return 1 if errors else 0


async def _load(env: str | None, path: Path) -> int:
    container = await build_container(load_settings(env=env))
    n = 0
    for line in (await asyncio.to_thread(path.read_text)).splitlines():
        if line.strip():
            result = await container.ingest.ingest(Document.model_validate_json(line))
            n += result.chunks
    print(f"indexed {n} chunks")
    await container.aclose()
    return 0


async def _replay_dlq(env: str | None, limit: int) -> int:
    container = await build_container(load_settings(env=env))
    items = await container.ports.dlq.list(limit=limit)
    for item in items:
        await container.ports.queue.enqueue(item.job.model_copy(update={"attempts": 0, "idempotency_key": None}))
        await container.ports.dlq.remove(item.job.job_id)
    print(f"replayed {len(items)} jobs")
    await container.aclose()
    return 0


async def _migrate(env: str | None, action: str, revision: str) -> int:
    from genai_platform.bootstrap import migrate

    settings = load_settings(env=env)
    if action == "upgrade":
        print(await migrate.upgrade(settings, revision))
    elif action == "downgrade":
        print(await migrate.downgrade(settings, revision))
    else:
        print(await migrate.current(settings))
    return 0


async def _reindex_stale(env: str | None, tenant: str | None, all_documents: bool) -> int:
    container = await build_container(load_settings(env=env))
    report = await container.ingest.reindex(tenant_id=tenant, all_documents=all_documents)
    print(json.dumps({"index_profile": container.ingest.index_profile, **report.__dict__}))
    await container.aclose()
    return 1 if report.failed else 0


async def _prompts(env: str | None, args: argparse.Namespace) -> int:
    from genai_platform.domain.models.prompts import PromptDraft

    container = await build_container(load_settings(env=env))
    reg, store = container.prompts, container.ports.prompt_store
    tenant = args.tenant
    try:
        if args.action == "list":
            for name in await store.names(tenant_id=tenant):
                labels = {lab.label: lab.version for lab in await store.labels(name, tenant_id=tenant)}
                print(f"{name}\t{labels}")
        elif args.action == "show":
            for t in await store.versions(args.name, tenant_id=tenant):
                print(f"--- {t.ref} ({t.created_by}, {t.created_at:%Y-%m-%d}) {t.changelog}\n{t.template}")
        elif args.action == "publish":
            text = await asyncio.to_thread(Path(args.file).read_text)
            t = await reg.publish(
                PromptDraft(
                    name=args.name, template=text, tenant_id=tenant, changelog=args.message or "", created_by="cli"
                ),
                labels=args.label or [],
            )
            print(f"published {t.ref}")
        elif args.action == "promote":
            lab = await reg.promote(
                args.name, args.version, args.label[0] if args.label else "production", actor="cli", tenant_id=tenant
            )
            print(f"{lab.name}:{lab.label} -> v{lab.version}")
        elif args.action == "rollback":
            lab = await reg.rollback(
                args.name, args.label[0] if args.label else "production", actor="cli", tenant_id=tenant
            )
            print(f"{lab.name}:{lab.label} -> v{lab.version}")
    finally:
        await container.aclose()
    return 0


async def _retention(env: str | None) -> int:
    from workers.retention_worker import governance_pass

    container = await build_container(load_settings(env=env))
    print(json.dumps(await governance_pass(container), default=str))
    await container.aclose()
    return 0


async def _privacy(env: str | None, action: str, tenant: str, subject: str) -> int:
    container = await build_container(load_settings(env=env))
    try:
        if action == "export":
            print((await container.compliance.export_subject(tenant, subject, actor="cli")).model_dump_json(indent=2))
        else:
            print((await container.compliance.erase_subject(tenant, subject, actor="cli")).model_dump_json(indent=2))
    finally:
        await container.aclose()
    return 0


async def _reap(env: str | None) -> int:
    container = await build_container(load_settings(env=env))
    report = await container.reaper.sweep()
    print(json.dumps(report.__dict__))
    await container.aclose()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="genai-platform")
    parser.add_argument("--env", default=None, help="environment overlay (default: $GENAI_ENV or local)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate-config")
    sub.add_parser("print-config")
    p = sub.add_parser("load", help="bulk-ingest a JSONL file of documents")
    p.add_argument("--file", type=Path, required=True)
    p = sub.add_parser("reindex", help="rebuild documents indexed under an old profile")
    p.add_argument("--tenant", default=None)
    p.add_argument("--all", action="store_true", help="rebuild every document, not only stale ones")
    p = sub.add_parser("migrate")
    p.add_argument("action", nargs="?", default="upgrade", choices=["upgrade", "downgrade", "current"])
    p.add_argument("--revision", default="head")
    p = sub.add_parser("prompts")
    p.add_argument("action", choices=["list", "show", "publish", "promote", "rollback"])
    p.add_argument("name", nargs="?")
    p.add_argument("--file", help="template file (publish)")
    p.add_argument("--version", type=int, help="version (promote)")
    p.add_argument("--label", action="append", help="label(s), default production")
    p.add_argument("--tenant", default=None, help="tenant-scoped override")
    p.add_argument("--message", "-m", default="", help="changelog")
    sub.add_parser("retention")
    p = sub.add_parser("privacy")
    p.add_argument("action", choices=["export", "erase"])
    p.add_argument("--tenant", required=True)
    p.add_argument("--subject", required=True)
    p = sub.add_parser("replay-dlq")
    p.add_argument("--limit", type=int, default=100)
    sub.add_parser("reap")
    args = parser.parse_args(argv)
    if args.cmd == "validate-config":
        return _validate(args.env)
    if args.cmd == "print-config":
        print(load_settings(env=args.env).model_dump_json(indent=2))
        return 0
    if args.cmd == "load":
        return asyncio.run(_load(args.env, args.file))
    if args.cmd == "reindex":
        return asyncio.run(_reindex_stale(args.env, args.tenant, args.all))
    if args.cmd == "migrate":
        return asyncio.run(_migrate(args.env, args.action, args.revision))
    if args.cmd == "prompts":
        return asyncio.run(_prompts(args.env, args))
    if args.cmd == "retention":
        return asyncio.run(_retention(args.env))
    if args.cmd == "privacy":
        return asyncio.run(_privacy(args.env, args.action, args.tenant, args.subject))
    if args.cmd == "replay-dlq":
        return asyncio.run(_replay_dlq(args.env, args.limit))
    return asyncio.run(_reap(args.env))


if __name__ == "__main__":
    raise SystemExit(main())
