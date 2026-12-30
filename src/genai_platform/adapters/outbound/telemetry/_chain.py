"""Audit hash chain: ``hash_n = sha256(hash_{n-1} | tenant | event | canonical(data) | ts)``.

Rewriting or deleting a row in the middle breaks every later hash, so tampering is detectable by
``verify_chain``. Retention purges remove the *oldest* rows; verification then starts from the
first remaining row's ``prev_hash`` (the chain stays verifiable after purges).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

GENESIS = "0" * 64


def chain_hash(prev: str, tenant_id: str, event: str, data: Mapping[str, Any], at: datetime) -> str:
    body = json.dumps(dict(data), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{prev}|{tenant_id}|{event}|{body}|{at.isoformat()}".encode()).hexdigest()


def verify_rows(rows: Sequence[Mapping[str, Any]]) -> bool:
    if not rows:
        return True
    prev = rows[0]["prev_hash"]
    for r in rows:
        if r["prev_hash"] != prev:
            return False
        expected = chain_hash(prev, r["tenant_id"], r["event"], r["data"], r["created_at"])
        if expected != r["hash"]:
            return False
        prev = r["hash"]
    return True
