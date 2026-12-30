"""Token pricing math (USD). Prices live in ``configs/models.yaml``."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from genai_platform.domain.models.messages import TokenUsage


class ModelPricing(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_per_1k_usd: float = Field(default=0.0, ge=0)
    output_per_1k_usd: float = Field(default=0.0, ge=0)

    def cost(self, usage: TokenUsage) -> float:
        return round(
            usage.input_tokens / 1000 * self.input_per_1k_usd + usage.output_tokens / 1000 * self.output_per_1k_usd,
            8,
        )

    def estimate(self, input_tokens: int, max_output_tokens: int) -> float:
        return self.cost(TokenUsage(input_tokens=input_tokens, output_tokens=max_output_tokens))
