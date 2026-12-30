"""Re-export: markdown structure parsing lives in the domain (pure, shared with parser adapters)."""

from genai_platform.domain.policies.markdown import parse_markdown

__all__ = ["parse_markdown"]
