"""Shared helpers for the in-process LLM judges.

Used by the Langfuse gallery judges (``gallery_judges``, ``gallery_xai``), ``self_correction``
and the SIMXAI paper-protocol judges: the gateway call with retries, tool-result extraction,
tool and model catalog rendering, and the reasons log.

The judge model comes from ``JUDGE_INPROC_MODEL`` and defaults to ``deepseek-v4-pro`` (a
reasoning model: ``JUDGE_INPROC_MAX_TOKENS``, default 32000, must cover its hidden reasoning).
That model is not calibrated against human labels yet.

Reasons: Langfuse 4.77.0 stores scores without their comment, so each judge's one-sentence
reason is appended to a local JSONL log (``judge-reasons/``) instead.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "deepseek-v4-pro"
MAX_TOKENS = int(os.environ.get("JUDGE_INPROC_MAX_TOKENS", "32000"))
RETRIES = int(os.environ.get("JUDGE_INPROC_RETRIES", "6"))
RETRY_BASE_SECONDS = 5.0
RETRY_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})
VERDICTS = ("true", "false", "unknown")
JUDGES_DIR = Path(__file__).resolve().parents[2] / "judges"
REASONS_DIR = Path(__file__).resolve().parents[2] / "judge-reasons"
API_URL = os.environ.get("SIMXAI_API_URL", "http://localhost:8001")
TOOLS_DIR = Path(__file__).resolve().parents[3] / "backend" / "src" / "agent" / "tools"


def parse_verdict(text: str) -> tuple[str, str]:
    """First word of the reply is the verdict; an unparseable reply is ``error``.

    ``unknown`` is a real verdict (no evidence, or the claim rests on context the judge
    cannot see). ``error`` means the judge produced no verdict at all. Neither is a pass,
    matching ``report.normalize_verdict``.
    """
    stripped = (text or "").strip().strip("`*\"'").strip()
    parts = stripped.split(maxsplit=1)
    first = parts[0].strip(".:,;`*\"'").lower() if parts else ""
    rest = parts[1].strip().lstrip("—–-:.,; ").strip() if len(parts) > 1 else ""
    if first in VERDICTS:
        return first, rest or stripped
    return "error", f"unparseable judge reply: {stripped[:200]!r}"


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        dumped = dump(mode="json")
        return dumped if isinstance(dumped, Mapping) else {}
    return {}


def load_tool_descriptions(tools_dir: Path = TOOLS_DIR) -> dict[str, str]:
    """Tool name -> docstring, read from the agent's tool sources without importing them.

    The docstring is the description the agent sees for each tool, so it is evidence
    about what a result means (for example which data a metric was computed on).
    The system prompt is deliberately not part of this: it holds policy, not evidence.
    """
    descriptions: dict[str, str] = {}
    for path in sorted(tools_dir.glob("*/tool.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and any(
                (
                    d.func.id
                    if isinstance(d, ast.Call) and isinstance(d.func, ast.Name)
                    else getattr(d, "id", "")
                )
                == "tool"
                for d in node.decorator_list
            ):
                doc = ast.get_docstring(node)
                if doc:
                    descriptions[node.name] = doc
    return descriptions


def extract_fields(input_mapping: Any, output_payload: Any) -> tuple[str, str, str]:
    """Question, answer and tool-result context, as the server-side judges map them.

    question <- input ``$.turns[*].text``; answer <- output
    ``$.transcript.turns[*].answer``; context <- output
    ``$.transcript.turns[*].tool_calls[*]`` (arguments and result, or the error).
    """
    case_input = _as_mapping(input_mapping)
    payload = _as_mapping(output_payload)
    transcript = _as_mapping(payload.get("transcript"))
    turns = transcript.get("turns") or []

    question = "\n".join(
        str(turn.get("text", ""))
        for turn in (case_input.get("turns") or [])
        if isinstance(turn, Mapping)
    )
    answers: list[str] = []
    context_parts: list[str] = []
    for turn in turns:
        turn_map = _as_mapping(turn)
        answer = turn_map.get("answer")
        if answer:
            answers.append(str(answer))
        for call in turn_map.get("tool_calls") or []:
            call_map = _as_mapping(call)
            name = call_map.get("name", "tool")
            args = call_map.get("args") or {}
            label = f"{name}({json.dumps(args, default=str)})" if args else name
            result = call_map.get("result")
            if result is not None:
                context_parts.append(
                    f"{label}: "
                    + (result if isinstance(result, str) else json.dumps(result, default=str))
                )
            else:
                # A failed or refused call has no result. Its error is the evidence the
                # failure-related judges need, so it is passed on instead of dropped.
                error = call_map.get("error")
                kind = call_map.get("error_kind") or "no result"
                detail = (
                    json.dumps(error, default=str) if error is not None else "no error recorded"
                )
                context_parts.append(f"{label}: FAILED ({kind}): {detail}")
    context = "\n".join(context_parts) if context_parts else "(no tool results)"
    return question, "\n".join(answers), context


def load_model_catalog(api_url: str = API_URL) -> dict[str, Mapping[str, Any]]:
    """Model id -> registry entry from the SIMXAI ``/models`` route; empty if unreachable.

    The agent sees this registry data (feature names, algorithm, dataset), so it is
    evidence for the judge. An unreachable API only means the judge sees no catalog.
    """
    url = api_url.rstrip("/") + "/models"
    if not url.startswith(("https://", "http://")):
        return {}
    try:
        with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310
            payload = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, ValueError):
        return {}
    entries = payload if isinstance(payload, list) else _as_mapping(payload).get("models") or []
    return {str(m["model_id"]): m for m in entries if isinstance(m, Mapping) and m.get("model_id")}


def render_model_catalog(ids: Sequence[str], catalog: Mapping[str, Mapping[str, Any]]) -> str:
    """Every registered model, the ones the agent used first.

    The agent is shown the whole registry each turn, so an answer that names a model
    or feature without any tool call can still be checked against it.
    """
    ordered = [model_id for model_id in ids if model_id in catalog]
    ordered += [model_id for model_id in catalog if model_id not in ids]
    return "\n".join(
        json.dumps(catalog[model_id], ensure_ascii=False, default=str) for model_id in ordered
    )


def render_tool_descriptions(names: Sequence[str], descriptions: Mapping[str, str]) -> str:
    return "\n\n".join(f"{name}: {descriptions[name]}" for name in names if name in descriptions)


def call_judge(system: str, user: str, *, model: str, base_url: str, api_key: str) -> str:
    """One OpenAI-compatible chat call at temperature 0 (stdlib only)."""
    body = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
    ).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"
    if not url.startswith(("https://", "http://")):
        raise RuntimeError("LLM_BASE_URL must be an http(s) URL")
    request = urllib.request.Request(  # noqa: S310 - scheme checked above
        url,
        data=body,
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
    )
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
                data = json.loads(response.read())
            break
        except urllib.error.HTTPError as exc:
            # 429 and 5xx (the gateway answers 529 "System is overloaded") are transient.
            if exc.code in RETRY_CODES and attempt < RETRIES:
                time.sleep(RETRY_BASE_SECONDS * 2**attempt)
                continue
            raise RuntimeError(f"judge HTTP {exc.code}: {exc.read()[:200]!r}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < RETRIES:
                time.sleep(RETRY_BASE_SECONDS * 2**attempt)
                continue
            raise RuntimeError(f"judge network error: {exc}") from exc
    return str(data["choices"][0]["message"]["content"] or "")


def _input_fingerprint(input_mapping: Any) -> str:
    """Stable id for one item's input, so reasons can be joined back to items."""
    canonical = json.dumps(input_mapping, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _append_reason(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def default_reasons_path(stamp: str) -> Path:
    """Local JSONL log for one run (under ``langfuse_eval/judge-reasons``, git-ignored)."""
    return REASONS_DIR / f"{stamp}.jsonl"
