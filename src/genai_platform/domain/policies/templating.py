"""Logic-free prompt templates: ``{{ variable }}`` substitution only.

No expressions, loops, attribute access or filters, so a template edited by an operator can never
execute code. Rendering fails loudly on missing *and* on unexpected variables, catching template /
caller drift at the first request instead of silently sending ``{{question}}`` to the model.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from genai_platform.domain.errors import ConfigurationError

VAR_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


def template_variables(template: str) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for m in VAR_RE.finditer(template):
        seen.setdefault(m.group(1), None)
    return tuple(seen)


def render_template(template: str, variables: Mapping[str, object], *, strict: bool = True) -> str:
    needed = set(template_variables(template))
    missing = needed - set(variables)
    if missing:
        raise ConfigurationError(f"prompt variables missing: {sorted(missing)}")
    if strict:
        extra = set(variables) - needed
        if extra:
            raise ConfigurationError(f"prompt variables not used by template: {sorted(extra)}")
    return VAR_RE.sub(lambda m: str(variables[m.group(1)]), template)
