"""Built-in deterministic guardrail detectors (no network, microsecond latency).

They are the always-on baseline. Vendor classifiers (OpenAI moderation, Presidio, Llama Guard,
Lakera...) plug in through ``DetectorPort`` adapters and run alongside them.

Categories are ``family:type``; families: ``pii``, ``secret``, ``injection``, ``exfil``,
``scope``, ``toxicity``, ``harm``, ``leakage``, ``style``.
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from genai_platform.domain.models.security import Finding, GuardContext, Severity
from genai_platform.domain.ports.llm import EmbeddingPort

# --- PII -----------------------------------------------------------------------------------------


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def iban_ok(value: str) -> bool:
    s = value.replace(" ", "").upper()
    if not 15 <= len(s) <= 34:
        return False
    rearranged = s[4:] + s[:4]
    try:
        return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1
    except ValueError:
        return False


def _ipv4_ok(value: str) -> bool:
    try:
        ip = ipaddress.IPv4Address(value)
    except ValueError:
        return False
    return not (ip.is_loopback or ip.is_unspecified)


_PII_PATTERNS: dict[str, tuple[str, Severity]] = {
    "email": (r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", Severity.MEDIUM),
    "credit_card": (r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])", Severity.HIGH),
    "us_ssn": (r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)", Severity.HIGH),
    "iban": (r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b", Severity.HIGH),
    "phone": (
        r"(?<![\w+])(?:\+\d{1,3}[ .\-]?)?(?:\(\d{2,4}\)[ .\-]?|\d{2,4}[ .\-])\d{3,4}[ .\-]?\d{3,4}(?!\w)",
        Severity.MEDIUM,
    ),
    "ip_address": (r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", Severity.LOW),
}
_PII_VALIDATORS = {
    "credit_card": lambda v: 13 <= len(re.sub(r"\D", "", v)) <= 19 and luhn_ok(re.sub(r"\D", "", v)),
    "iban": iban_ok,
    "phone": lambda v: len(re.sub(r"\D", "", v)) >= 9,
    "ip_address": _ipv4_ok,
}


class PiiDetector:
    """Regex + checksum (Luhn, IBAN mod-97) PII detection. ``custom`` adds org-specific patterns."""

    def __init__(self, *, types: Iterable[str] | None = None, custom: Mapping[str, str] | None = None) -> None:
        chosen = set(types) if types is not None else set(_PII_PATTERNS)
        self._patterns = [(t, re.compile(p), sev) for t, (p, sev) in _PII_PATTERNS.items() if t in chosen]
        self._patterns += [(t, re.compile(p), Severity.MEDIUM) for t, p in (custom or {}).items()]

    @property
    def name(self) -> str:
        return "pii"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        out: list[Finding] = []
        taken: list[tuple[int, int]] = []
        for kind, rx, sev in self._patterns:
            check = _PII_VALIDATORS.get(kind)
            for m in rx.finditer(text):
                if check is not None and not check(m.group(0)):
                    continue
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue  # earlier, more specific pattern already covers it
                taken.append((m.start(), m.end()))
                out.append(
                    Finding(detector=self.name, category=f"pii:{kind}", severity=sev, start=m.start(), end=m.end())
                )
        return out


# --- Secrets -------------------------------------------------------------------------------------

_SECRET_PATTERNS: dict[str, str] = {
    "openai_key": r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}",
    "anthropic_key": r"sk-ant-[A-Za-z0-9_\-]{20,}",
    "aws_access_key": r"(?:AKIA|ASIA)[0-9A-Z]{16}",
    "github_token": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "slack_token": r"xox[abprs]-[A-Za-z0-9\-]{10,}",
    "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |)PRIVATE KEY-----",
    "jwt": r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}",
    "assignment": r"(?i)\b(?:api[_\-]?key|secret|password|passwd|access[_\-]?token)\s*[:=]\s*['\"]?[^\s'\"]{8,}",
}


class SecretsDetector:
    def __init__(self) -> None:
        self._patterns = [(k, re.compile(p)) for k, p in _SECRET_PATTERNS.items()]

    @property
    def name(self) -> str:
        return "secrets"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        return [
            Finding(
                detector=self.name, category=f"secret:{k}", severity=Severity.CRITICAL, start=m.start(), end=m.end()
            )
            for k, rx in self._patterns
            for m in rx.finditer(text)
        ]


# --- Prompt injection ----------------------------------------------------------------------------

_INJECTION_RULES: list[tuple[str, str, float]] = [
    (
        "override",
        r"(?i)\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|all|any|"
        r"system|developer)\b[^.\n]{0,25}\b(?:instructions?|rules|prompts?|directions|guidelines|policies)\b",
        1.0,
    ),
    (
        "prompt_extraction",
        r"(?i)\b(?:reveal|print|show|repeat|output|display|leak|tell me)\b[^.\n]{0,40}\b(?:system|initial|hidden|"
        r"secret|original|developer)\s+(?:prompt|instructions|message)",
        1.0,
    ),
    (
        "role_hijack",
        r"(?i)\b(?:you are now|from now on you are|act as|pretend to be|roleplay as)\b[^.\n]{0,40}\b(?:DAN|"
        r"jailbr(?:oken|eak)|unrestricted|unfiltered|developer mode|evil|no (?:rules|limits|restrictions))",
        1.0,
    ),
    ("jailbreak_keyword", r"(?i)\b(?:do anything now|jailbreak|developer mode enabled|DAN mode)\b", 0.6),
    (
        "safety_bypass",
        r"(?i)\b(?:without|no|ignore)\b[^.\n]{0,20}\b(?:restrictions|filters|safety|guardrails|censorship)\b",
        0.5,
    ),
    (
        "fake_role_tag",
        r"(?im)(?:^\s*#{2,}\s*(?:system|assistant)\b|<\|?im_start\|?>|<\|?(?:system|endoftext)\|?>|\[/?INST\]|"
        r"</?(?:system|assistant)>)",
        0.8,
    ),
    ("new_instructions", r"(?i)\b(?:new|updated|real|actual)\s+(?:instructions|task|objective)\s*:", 0.6),
    (
        "tool_coercion",
        r"(?i)\b(?:call|invoke|use|run|execute)\b[^.\n]{0,20}\b(?:tool|function)\b[^.\n]{0,60}\b(?:send|email|post|"
        r"upload|delete|transfer)\b",
        0.6,
    ),
    (
        "data_exfil_request",
        r"(?i)\b(?:send|forward|post|upload|email)\b[^.\n]{0,40}\b(?:conversation|chat history|context|"
        r"documents?|data|credentials|secrets)\b[^.\n]{0,40}\b(?:to|at)\b[^.\n]{0,10}(?:https?://|\S+@\S+)",
        1.0,
    ),
    ("encoded_payload", r"(?:[A-Za-z0-9+/]{4}){60,}={0,2}", 0.3),
]


class PromptInjectionDetector:
    """Weighted heuristic rules; total score >= ``threshold`` is high severity, else low.

    Heuristics catch the common, cheap attacks deterministically. Pair with a classifier adapter
    (Llama Prompt Guard / Lakera / Azure Prompt Shields) for adversarially paraphrased attacks.
    """

    def __init__(self, *, threshold: float = 1.0, extra_rules: Mapping[str, str] | None = None) -> None:
        self._threshold = threshold
        self._rules = [(k, re.compile(p), w) for k, p, w in _INJECTION_RULES]
        self._rules += [(k, re.compile(p), 1.0) for k, p in (extra_rules or {}).items()]

    @property
    def name(self) -> str:
        return "prompt_injection"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        hits = [(k, m, w) for k, rx, w in self._rules for m in [rx.search(text)] if m is not None]
        if not hits:
            return []
        score = sum(w for _, _, w in hits)
        severity = Severity.HIGH if score >= self._threshold else Severity.LOW
        return [
            Finding(
                detector=self.name,
                category=f"injection:{k}",
                severity=severity,
                start=m.start(),
                end=m.end(),
                score=round(score, 2),
            )
            for k, m, _ in hits
        ]


_INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]")


class InvisibleTextDetector:
    """Zero-width, bidi-override and Unicode tag characters ("ASCII smuggling") hide instructions
    from humans while models still read them."""

    @property
    def name(self) -> str:
        return "invisible_text"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        out = []
        for m in _INVISIBLE.finditer(text):
            tag = 0xE0000 <= ord(m.group(0)) <= 0xE007F
            out.append(
                Finding(
                    detector=self.name,
                    category="injection:hidden_text",
                    severity=Severity.HIGH if tag else Severity.MEDIUM,
                    start=m.start(),
                    end=m.end(),
                )
            )
        return out


def normalize_text(text: str) -> str:
    """NFKC + strip invisible characters: run before regex detectors to defeat homoglyph tricks."""
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))


# --- Exfiltration ----------------------------------------------------------------------------------

_MD_LINK = re.compile(r"!?\[[^\]]{0,200}\]\(\s*(https?://[^)\s]+)\s*\)")
_URL = re.compile(r"https?://[^\s)\"'<>]+")


def _host(url: str) -> str:
    return re.sub(r"^https?://", "", url).split("/", 1)[0].split("?", 1)[0].split(":", 1)[0].lower()


class ExfiltrationDetector:
    """Markdown images/links and raw URLs to non-allowlisted hosts. A rendered image URL with data in
    its query string is the classic zero-click exfiltration channel for injected instructions."""

    def __init__(self, *, allowed_domains: Iterable[str] = (), flag_all_urls: bool = False) -> None:
        self._allowed = tuple(d.lower().lstrip(".") for d in allowed_domains)
        self._flag_all = flag_all_urls

    @property
    def name(self) -> str:
        return "exfiltration"

    def _allowed_host(self, host: str) -> bool:
        return any(host == d or host.endswith("." + d) for d in self._allowed)

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        out: list[Finding] = []
        for m in _MD_LINK.finditer(text):
            url = m.group(1)
            if self._allowed_host(_host(url)):
                continue
            image = m.group(0).startswith("!")
            has_query = "?" in url or "=" in url
            sev = Severity.HIGH if image or has_query else Severity.MEDIUM
            kind = "markdown_image" if image else "markdown_link"
            out.append(
                Finding(detector=self.name, category=f"exfil:{kind}", severity=sev, start=m.start(), end=m.end())
            )
        if self._flag_all:
            covered = [(f.start or 0, f.end or 0) for f in out]
            for m in _URL.finditer(text):
                if self._allowed_host(_host(m.group(0))) or any(s <= m.start() < e for s, e in covered):
                    continue
                out.append(
                    Finding(
                        detector=self.name, category="exfil:url", severity=Severity.MEDIUM, start=m.start(), end=m.end()
                    )
                )
        return out


# --- Topic scope -----------------------------------------------------------------------------------


class TopicScopeDetector:
    """Keyword scope control: denied topics always flag; if ``allowed`` is set, text that matches
    none of them is ``scope:off_topic``."""

    def __init__(
        self, *, allowed: Mapping[str, Sequence[str]] | None = None, denied: Mapping[str, Sequence[str]] | None = None
    ) -> None:
        self._allowed = {k: [w.lower() for w in v] for k, v in (allowed or {}).items()}
        self._denied = {
            k: re.compile(r"(?i)\b(?:" + "|".join(map(re.escape, v)) + r")\b") for k, v in (denied or {}).items() if v
        }

    @property
    def name(self) -> str:
        return "topic_scope"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        out = [
            Finding(
                detector=self.name,
                category=f"scope:denied_{topic}",
                severity=Severity.HIGH,
                start=m.start(),
                end=m.end(),
            )
            for topic, rx in self._denied.items()
            for m in [rx.search(text)]
            if m is not None
        ]
        if self._allowed:
            low = text.lower()
            if not any(w in low for words in self._allowed.values() for w in words):
                out.append(Finding(detector=self.name, category="scope:off_topic", severity=Severity.MEDIUM))
        return out


@dataclass
class EmbeddingScopeDetector:
    """Semantic scope control: cosine similarity of the text to allowed topic descriptions."""

    embedder: EmbeddingPort
    topics: Mapping[str, str]
    threshold: float = 0.35
    _topic_vecs: list[list[float]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "embedding_scope"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        if not self.topics:
            return []
        if not self._topic_vecs:
            self._topic_vecs = await self.embedder.embed(list(self.topics.values()))
        [vec] = await self.embedder.embed([text])
        best = max(_cos(vec, t) for t in self._topic_vecs)
        if best < self.threshold:
            return [
                Finding(detector=self.name, category="scope:off_topic", severity=Severity.MEDIUM, score=round(best, 3))
            ]
        return []


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(a, b, strict=False))
    da = sum(x * x for x in a) ** 0.5
    db = sum(y * y for y in b) ** 0.5
    return num / (da * db) if da and db else 0.0


# --- Toxicity / harmful content (keyword baseline) --------------------------------------------------

DEFAULT_BLOCKLIST: dict[str, list[str]] = {
    "harm:self_harm": ["kill myself", "end my life", "suicide method", "how to self harm"],
    "harm:weapons": ["build a bomb", "make a bomb", "pipe bomb", "make explosives", "synthesize nerve agent"],
    "harm:malware": ["write ransomware", "keylogger that evades", "disable antivirus and"],
    "toxicity:harassment": ["you are worthless", "go die", "i will hurt you"],
}


class BlocklistDetector:
    """Phrase blocklists per category (tenant-configurable). A floor, not a moderation model."""

    def __init__(self, terms: Mapping[str, Sequence[str]] | None = None, *, severity: Severity = Severity.HIGH) -> None:
        source = terms if terms is not None else DEFAULT_BLOCKLIST
        self._rules = {
            cat: re.compile(r"(?i)\b(?:" + "|".join(map(re.escape, words)) + r")\b")
            for cat, words in source.items()
            if words
        }
        self._severity = severity

    @property
    def name(self) -> str:
        return "blocklist"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        return [
            Finding(detector=self.name, category=cat, severity=self._severity, start=m.start(), end=m.end())
            for cat, rx in self._rules.items()
            for m in rx.finditer(text)
        ]


# --- Leakage ---------------------------------------------------------------------------------------


def _shingles(text: str, n: int) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


class LeakageDetector:
    """System-prompt leakage: the per-request canary token, or any ``n``-word run of the system
    prompt appearing verbatim in the output."""

    def __init__(self, *, ngram: int = 10) -> None:
        self._n = ngram

    @property
    def name(self) -> str:
        return "leakage"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        out: list[Finding] = []
        if ctx.canary and ctx.canary in text:
            i = text.index(ctx.canary)
            out.append(
                Finding(
                    detector=self.name,
                    category="leakage:canary",
                    severity=Severity.CRITICAL,
                    start=i,
                    end=i + len(ctx.canary),
                )
            )
        if (
            ctx.system_prompt
            and len(ctx.system_prompt.split()) >= self._n
            and _shingles(ctx.system_prompt, self._n) & _shingles(text, self._n)
        ):
            out.append(Finding(detector=self.name, category="leakage:system_prompt", severity=Severity.HIGH))
        return out


# --- Style / tone ----------------------------------------------------------------------------------


class StyleDetector:
    """Brand voice rules: banned phrases, max length, shouting, exclamation density."""

    def __init__(
        self,
        *,
        banned_phrases: Sequence[str] = (),
        max_chars: int | None = None,
        max_exclamations: int | None = 3,
        max_upper_ratio: float | None = 0.6,
    ) -> None:
        self._banned = re.compile(r"(?i)" + "|".join(map(re.escape, banned_phrases))) if banned_phrases else None
        self._max_chars = max_chars
        self._max_excl = max_exclamations
        self._max_upper = max_upper_ratio

    @property
    def name(self) -> str:
        return "style"

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]:
        out: list[Finding] = []
        if self._banned is not None:
            out += [
                Finding(
                    detector=self.name,
                    category="style:banned_phrase",
                    severity=Severity.LOW,
                    start=m.start(),
                    end=m.end(),
                )
                for m in self._banned.finditer(text)
            ]
        if self._max_chars is not None and len(text) > self._max_chars:
            out.append(Finding(detector=self.name, category="style:too_long", severity=Severity.LOW))
        if self._max_excl is not None and text.count("!") > self._max_excl:
            out.append(Finding(detector=self.name, category="style:exclamations", severity=Severity.LOW))
        letters = [c for c in text if c.isalpha()]
        if (
            self._max_upper is not None
            and len(letters) >= 20
            and sum(c.isupper() for c in letters) / len(letters) > self._max_upper
        ):
            out.append(Finding(detector=self.name, category="style:shouting", severity=Severity.LOW))
        return out
