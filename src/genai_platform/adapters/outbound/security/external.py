"""Vendor guardrail classifiers implementing ``DetectorPort``.

* ``OpenAIModerationDetector``: OpenAI ``/v1/moderations`` (harassment, hate, self-harm,
  sexual, violence, illicit...). Free to call, needs ``OPENAI_API_KEY``.
* ``PresidioPiiDetector``: Microsoft Presidio analyzer (NER-based PII in many languages);
  ``pip install presidio-analyzer`` + a spaCy model, runs locally.

Both fail closed or open according to ``guardrails.fail_closed`` (handled by the service).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from genai_platform.domain.models.security import Finding, GuardContext, Severity


class OpenAIModerationDetector:
    def __init__(
        self,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        model: str = "omni-moderation-latest",
        timeout_seconds: float = 3.0,
    ) -> None:
        self._key_env = api_key_env
        self._url = base_url.rstrip("/") + "/moderations"
        self._model = model
        self._timeout = timeout_seconds

    @property
    def name(self) -> str:
        return "openai_moderation"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        import httpx

        key = os.environ.get(self._key_env)
        if not key:
            raise RuntimeError(f"{self._key_env} not set")
        async with httpx.AsyncClient(timeout=self._timeout) as client:  # TODO(live-adapter)
            resp = await client.post(
                self._url, headers={"Authorization": f"Bearer {key}"}, json={"model": self._model, "input": text}
            )
            resp.raise_for_status()
            result = resp.json()["results"][0]
        out = []
        for category, flagged in result.get("categories", {}).items():
            if flagged:
                score = float(result.get("category_scores", {}).get(category, 1.0))
                family = "harm" if category.startswith(("self-harm", "violence", "illicit")) else "toxicity"
                out.append(
                    Finding(
                        detector=self.name,
                        category=f"{family}:{category.replace('/', '_')}",
                        severity=Severity.HIGH if score >= 0.8 else Severity.MEDIUM,
                        score=score,
                    )
                )
        return out


class PresidioPiiDetector:
    def __init__(
        self, *, language: str = "en", score_threshold: float = 0.5, entities: list[str] | None = None
    ) -> None:
        self._language = language
        self._threshold = score_threshold
        self._entities = entities
        self._engine: Any = None

    @property
    def name(self) -> str:
        return "presidio"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        def analyze() -> list[Any]:
            if self._engine is None:
                from presidio_analyzer import AnalyzerEngine  # TODO(live-adapter): pip install presidio-analyzer

                self._engine = AnalyzerEngine()
            results: list[Any] = self._engine.analyze(
                text=text, language=self._language, entities=self._entities, score_threshold=self._threshold
            )
            return results

        return [
            Finding(
                detector=self.name,
                category=f"pii:{r.entity_type.lower()}",
                severity=Severity.HIGH if r.score >= 0.85 else Severity.MEDIUM,
                start=r.start,
                end=r.end,
                score=float(r.score),
            )
            for r in await asyncio.to_thread(analyze)
        ]
