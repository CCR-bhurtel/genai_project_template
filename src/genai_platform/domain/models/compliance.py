"""Retention and data-subject-request (GDPR/CCPA) value objects."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DataClass(StrEnum):
    DOCUMENTS = "documents"
    FEEDBACK = "feedback"
    RESPONSES = "responses"
    APPROVALS = "approvals"
    AUDIT = "audit"
    EPISODIC = "episodic"


class RetentionReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_at: datetime
    purged: dict[str, int] = Field(default_factory=dict)
    skipped_legal_hold: int = 0


class ErasureReport(BaseModel):
    """Receipt of a right-to-erasure request. Contains counts only, never the erased data."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    tenant_id: str
    subject_id: str
    counts: dict[str, int]
    completed_at: datetime


class SubjectExport(BaseModel):
    """Right-of-access export (DSAR)."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str
    subject_id: str
    generated_at: datetime
    data: dict[str, list[dict[str, Any]]]
