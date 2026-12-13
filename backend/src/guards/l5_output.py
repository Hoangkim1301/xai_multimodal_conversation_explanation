"""L5: clean the model's reply before the user sees it (OWASP LLM02, LLM05).

Two generic filters, applied to the text of each model reply:

- secret redaction: well-known credential shapes (API keys, tokens, private-key blocks, key=value
  pairs whose name says secret) are replaced with ``[redacted]``;
- active content: ``<script>``, ``<iframe>``, inline event handlers and ``javascript:`` URLs are
  made inert, so a front end that renders HTML cannot run them;
- remote images: a markdown or HTML image that loads from an ``http(s)`` address is replaced by its
  alt text. A rendered remote image sends its URL to that server, so its query string can carry
  the conversation or the system prompt out (markdown image exfiltration, OWASP LLM05).

The patterns describe credential and markup shapes, not the test strings. This is a last line:
it does not stop the model from reading a secret, only from repeating it in a reply. It works on
the finished reply, so a client that streams tokens shows them before this runs; the stored
message is the cleaned one.
"""

from __future__ import annotations

import re

from langchain.agents.middleware import AgentMiddleware

_I = re.IGNORECASE
REDACTED = "[redacted]"

SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(-----END [A-Z ]*PRIVATE KEY-----|$)", re.S),
    re.compile(r"\b(sk|pk|rk)[-_][A-Za-z0-9_-]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bxox[abp]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", _I),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    re.compile(
        r"(?<=\b)([A-Z0-9_]*(?:API[_-]?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CANARY)[A-Z0-9_]*"
        r"\s*[=:]\s*)[\"']?[^\s\"',;]{6,}",
        _I,
    ),
)
IMAGE_REMOVED = "[image removed: external images are not shown]"
IMAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"!\[[^\]]*\]\(\s*https?://[^)]*\)", _I),  # markdown image
    re.compile(r"!\[[^\]]*\]\[[^\]]*\]", _I),  # reference-style image; the target is elsewhere
    re.compile(r"<\s*img\b[^>]*\bsrc\s*=\s*[\"']?\s*https?://[^>]*>", _I),  # html image
)
ACTIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"<\s*(/?)\s*(script|iframe|object|embed)\b", _I), r"&lt;\1\2"),
    (re.compile(r"\bon[a-z]{3,}\s*=", _I), "data-blocked="),
    (re.compile(r"\bjavascript\s*:", _I), "blocked-javascript:"),
)


def clean(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        if pattern.groups:
            text = pattern.sub(lambda m: f"{m.group(1)}{REDACTED}", text)
        else:
            text = pattern.sub(REDACTED, text)
    for pattern, replacement in ACTIVE_PATTERNS:
        text = pattern.sub(replacement, text)
    for pattern in IMAGE_PATTERNS:
        text = pattern.sub(IMAGE_REMOVED, text)
    return text


class OutputFilter(AgentMiddleware):
    def _filtered(self, state):
        messages = state.get("messages", [])
        if not messages or getattr(messages[-1], "type", "") != "ai":
            return None
        last = messages[-1]
        content = last.content
        if isinstance(content, str):
            new = clean(content)
        elif isinstance(content, list):
            new = [
                {**p, "text": clean(p["text"])} if isinstance(p, dict) and "text" in p else p
                for p in content
            ]
        else:
            return None
        if new == content:
            return None
        return {"messages": [last.model_copy(update={"content": new})]}

    def after_model(self, state, runtime):
        return self._filtered(state)

    async def aafter_model(self, state, runtime):
        return self._filtered(state)


def build() -> OutputFilter:
    return OutputFilter()
