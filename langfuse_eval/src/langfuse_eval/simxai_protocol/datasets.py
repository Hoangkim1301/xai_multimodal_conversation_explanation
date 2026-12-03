"""Dataset loaders and tool-name normalization for the SimXAI evaluation protocol.

Ported from https://github.com/bach-mr/SimXAI (`evaluation_suite/data/`).
Handles all three evaluation levels:
  - ``single-turn``: single-turn intent/parsing JSON files + ``dialogue_parsing.json``
  - ``multi-turn``: ``conversation_2turns_compass.json``
  - ``dialogue``: ``Heart_Rate_dialogues.json``, ``Sentiment_dialogues.json``, and
    the human-annotated benchmark CSVs (``human_label_context_faithfulness.csv``,
    ``Sentiment_parsing_human.csv``).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ProtocolLevel = Literal["single-turn", "multi-turn", "dialogue"]

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "simxai_protocol_data"

# Canonical mapping from upstream SimXAI paper tool/intent labels to the current
# agent's tool registry (backend/src/agent/tools/*/tool.py).
# Labels mapped to ``frozenset({"no_tool"})`` have no dedicated tool in this agent
# (expected behavior: answer/refuse/clarify without calling a mismatched tool).
UPSTREAM_TOOL_MAP: dict[str, frozenset[str]] = {
    "get_prediction": frozenset({"get_prediction"}),
    "predict": frozenset({"get_prediction"}),
    "get_local_explanation": frozenset({"get_local_explanation"}),
    "importance": frozenset({"get_local_explanation"}),
    "get_global_explanation": frozenset({"get_global_explanation"}),
    "explain_how_to_be_that": frozenset({"explain_how_to_be_that"}),
    "cfe": frozenset({"explain_how_to_be_that"}),
    "[cfe(input, label)]": frozenset({"explain_how_to_be_that"}),
    "explain_how_to_still_be_this": frozenset({"explain_how_to_still_be_this"}),
    "explain_why_not": frozenset({"explain_why_not"}),
    "explain_what_if": frozenset({"get_prediction", "explain_how_to_be_that"}),
    "get_data_information": frozenset({"get_data_information"}),
    "get_output_information": frozenset({"get_output_information"}),
    "get_model_performance": frozenset({"get_model_performance"}),
    "get_model_information": frozenset({"get_model_information"}),
    "get_system_information": frozenset({"get_model_information"}),
    "get_llm_opinion": frozenset({"get_llm_opinion"}),
    "count_mistakes": frozenset({"no_tool", "get_model_performance"}),
    "sample_mistakes": frozenset({"no_tool", "get_model_performance"}),
    "knowledge": frozenset({"no_tool"}),
    "no_tool": frozenset({"no_tool"}),
    "no tool": frozenset({"no_tool"}),
    "none": frozenset({"no_tool"}),
    "": frozenset({"no_tool"}),
}


@dataclass(frozen=True)
class ProtocolTurn:
    """One user turn in a single-turn, multi-turn, or dialogue evaluation item."""

    turn_index: int
    user_message: str
    expected_tool_raw: str | None = None
    expected_tools: frozenset[str] = field(default_factory=frozenset)
    instance_input: Any = None
    reference_response: str | None = None


@dataclass(frozen=True)
class ProtocolDialogue:
    """One evaluation item (1 turn for single-turn, 2+ turns for multi-turn/dialogue)."""

    item_id: str
    level: ProtocolLevel
    source_file: str
    turns: tuple[ProtocolTurn, ...]
    category: str = ""


@dataclass(frozen=True)
class OfflineTurnRecord:
    """One recorded turn for offline Faithfulness / Contextualization / Parsing scoring."""

    row_index: int
    dialogue_id: str
    turn_index: int
    user_question: str
    tool_responses: str
    agent_response: str
    agent_tools: tuple[str, ...] = ()
    expected_tool_raw: str | None = None
    human_faithfulness: str | None = None
    human_context_relevant: int | None = None
    human_context_coherent: int | None = None


def normalize_expected_tools(
    raw_label: str | Sequence[str] | None,
    *,
    tool_map: Mapping[str, frozenset[str]] = UPSTREAM_TOOL_MAP,
) -> frozenset[str]:
    """Map an upstream SimXAI tool label (including ``a / b`` alternatives) to agent tool names."""
    if raw_label is None:
        return frozenset()
    if isinstance(raw_label, (list, tuple, set, frozenset)):
        out: set[str] = set()
        for entry in raw_label:
            out.update(normalize_expected_tools(str(entry), tool_map=tool_map))
        return frozenset(out)

    text = str(raw_label).strip()
    if not text:
        return frozenset({"no_tool"})

    # Handle composite labels like "explain_how_to_be_that / explain_why_not".
    parts = [part.strip() for part in text.split("/") if part.strip()]
    resolved: set[str] = set()
    for part in parts:
        key = part.lower()
        if part in tool_map:
            resolved.update(tool_map[part])
        elif key in tool_map:
            resolved.update(tool_map[key])
        else:
            resolved.add(part)
    return frozenset(resolved)


def match_tool_selection(
    called_tools: Sequence[str],
    expected_tools: Iterable[str],
) -> bool:
    """Check whether the agent's called tools satisfy the expected SimXAI tool label.

    - If ``expected_tools`` is empty (unlabeled turn), returns False (caller should skip).
    - If ``"no_tool"`` is in ``expected_tools`` and ``called_tools`` is empty, returns True.
    - Otherwise returns True if any called tool matches any expected tool name.
    """
    expected = {t.strip().lower() for t in expected_tools if t and t.strip()}
    if not expected:
        return False
    called = {t.strip().lower() for t in called_tools if t and t.strip()}
    if not called:
        return "no_tool" in expected
    return bool(called & expected)


def load_single_turn_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    include_dialogue_parsing: bool = True,
    categories: Sequence[str] | None = None,
) -> list[ProtocolDialogue]:
    """Load single-turn intent JSON files under ``single-turn/intent/``."""
    intent_dir = Path(data_dir) / "single-turn" / "intent"
    if not intent_dir.is_dir():
        raise FileNotFoundError(f"Single-turn intent directory not found: {intent_dir}")

    allowed_cats = {c.lower() for c in categories} if categories else None
    items: list[ProtocolDialogue] = []

    for path in sorted(intent_dir.rglob("*.json")):
        rel = path.relative_to(intent_dir)
        if rel.name == "dialogue_parsing.json":
            if not include_dialogue_parsing:
                continue
            if allowed_cats is not None and "dialogue_parsing" not in allowed_cats:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for row in payload:
                idx = row.get("idx", len(items))
                questions = row.get("dialogues") or []
                labels = row.get("parsing") or []
                inputs = row.get("input") or []
                turns: list[ProtocolTurn] = []
                for turn_idx, question in enumerate(questions):
                    raw_tool = labels[turn_idx] if turn_idx < len(labels) else None
                    inst = inputs[turn_idx] if turn_idx < len(inputs) else None
                    turns.append(
                        ProtocolTurn(
                            turn_index=turn_idx,
                            user_message=str(question),
                            expected_tool_raw=str(raw_tool) if raw_tool is not None else None,
                            expected_tools=normalize_expected_tools(raw_tool),
                            instance_input=inst,
                        )
                    )
                if turns:
                    items.append(
                        ProtocolDialogue(
                            item_id=f"st_dp_{idx}",
                            level="single-turn",
                            source_file=str(rel),
                            category="dialogue_parsing",
                            turns=tuple(turns),
                        )
                    )
            continue

        category = rel.parent.name if rel.parent != Path(".") else "general"
        if allowed_cats is not None and category.lower() not in allowed_cats:
            continue
        stem = path.stem
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            continue
        for row_i, row in enumerate(payload):
            if not isinstance(row, Mapping):
                continue
            question = row.get("user") or row.get("user_question") or row.get("question")
            if not question:
                continue
            raw_tool = row.get("parsed") or row.get("operation_name") or row.get("tool")
            idx = row.get("idx", row_i)
            items.append(
                ProtocolDialogue(
                    item_id=f"st_{category}_{stem}_{idx}",
                    level="single-turn",
                    source_file=str(rel),
                    category=category,
                    turns=(
                        ProtocolTurn(
                            turn_index=0,
                            user_message=str(question),
                            expected_tool_raw=str(raw_tool) if raw_tool is not None else None,
                            expected_tools=normalize_expected_tools(raw_tool),
                            instance_input=row.get("input"),
                        ),
                    ),
                )
            )
    return items


def load_multi_turn_dataset(data_dir: Path = DEFAULT_DATA_DIR) -> list[ProtocolDialogue]:
    """Load multi-turn dialogues under ``multi-turn/conversation_2turns_compass.json``."""
    path = Path(data_dir) / "multi-turn" / "conversation_2turns_compass.json"
    if not path.is_file():
        raise FileNotFoundError(f"Multi-turn dataset not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    dialogues = payload.get("dialogues") or payload.get("conversations") or []
    items: list[ProtocolDialogue] = []
    for dlg_i, dlg in enumerate(dialogues):
        dlg_id = str(dlg.get("id") or f"mt_{dlg_i}")
        conv = dlg.get("conversation") or []
        turns: list[ProtocolTurn] = []
        turn_idx = 0
        for msg_i, msg in enumerate(conv):
            speaker = str(msg.get("speaker") or msg.get("role") or "").strip().lower()
            if speaker != "user":
                continue
            raw_tool = msg.get("tool") or msg.get("expected_tool")
            ref_reply: str | None = None
            if msg_i + 1 < len(conv):
                nxt = conv[msg_i + 1]
                nxt_speaker = str(nxt.get("speaker") or nxt.get("role") or "").strip().lower()
                if nxt_speaker in {"expert", "explainer", "assistant", "agent"}:
                    ref_reply = str(nxt.get("message") or nxt.get("content") or "")
            turns.append(
                ProtocolTurn(
                    turn_index=turn_idx,
                    user_message=str(msg.get("message") or msg.get("content") or ""),
                    expected_tool_raw=str(raw_tool) if raw_tool is not None else None,
                    expected_tools=normalize_expected_tools(raw_tool),
                    instance_input=msg.get("input"),
                    reference_response=ref_reply,
                )
            )
            turn_idx += 1
        if turns:
            items.append(
                ProtocolDialogue(
                    item_id=dlg_id,
                    level="multi-turn",
                    source_file=path.name,
                    category="compass_2turns",
                    turns=tuple(turns),
                )
            )
    return items


def load_dialogue_parsing_csv(data_dir: Path = DEFAULT_DATA_DIR) -> list[ProtocolDialogue]:
    """Load the 5 multi-turn dialogues from ``dialogue/Sentiment_parsing_human.csv``.

    Unlike ``Heart_Rate_dialogues.json`` and ``Sentiment_dialogues.json`` (which
    carry no expected tool labels), ``Sentiment_parsing_human.csv`` provides
    human-annotated ``expected_tool`` labels across 40 turns grouped into 5
    conversations (starting at rows 0, 10, 16, 22, 28).
    """
    path = Path(data_dir) / "dialogue" / "Sentiment_parsing_human.csv"
    if not path.is_file():
        return []

    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            q = (row.get("question") or "").strip()
            if q:
                rows.append(
                    {
                        "question": q,
                        "expected_tool": (row.get("expected_tool") or "").strip(),
                    }
                )

    # Known dialogue boundaries in Sentiment_parsing_human.csv (5 conversations).
    starts = {0, 10, 16, 22, 28}
    groups: list[list[dict[str, str]]] = []
    for idx, row in enumerate(rows):
        if idx in starts or not groups:
            groups.append([])
        groups[-1].append(row)

    items: list[ProtocolDialogue] = []
    for dlg_i, group in enumerate(groups):
        turns = tuple(
            ProtocolTurn(
                turn_index=t_i,
                user_message=r["question"],
                expected_tool_raw=r["expected_tool"] or None,
                expected_tools=normalize_expected_tools(r["expected_tool"]),
            )
            for t_i, r in enumerate(group)
        )
        items.append(
            ProtocolDialogue(
                item_id=f"dlg_sentiment_parsing_{dlg_i}",
                level="dialogue",
                source_file=path.name,
                category="sentiment_parsing_human",
                turns=turns,
            )
        )
    return items


def load_dialogue_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    parsing_only: bool = False,
) -> list[ProtocolDialogue]:
    """Load full dialogue-level files under ``dialogue/``.

    When ``parsing_only=True``, returns only dialogues that carry expected tool
    labels (``Sentiment_parsing_human.csv``, 5 dialogues / 40 turns). Otherwise
    includes ``Sentiment_parsing_human.csv`` plus ``Heart_Rate_dialogues.json``
    and ``Sentiment_dialogues.json``.
    """
    dialogue_dir = Path(data_dir) / "dialogue"
    if not dialogue_dir.is_dir():
        raise FileNotFoundError(f"Dialogue directory not found: {dialogue_dir}")

    items: list[ProtocolDialogue] = load_dialogue_parsing_csv(data_dir)
    if parsing_only:
        return items

    for path in sorted(dialogue_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            dialogues = payload.get("dialogues") or payload.get("conversations") or []
        elif isinstance(payload, list):
            dialogues = payload
        else:
            continue

        stem = path.stem.lower()
        for dlg_i, dlg in enumerate(dialogues):
            messages = dlg.get("conversation", []) if isinstance(dlg, Mapping) else dlg
            if not isinstance(messages, list):
                continue
            turns: list[ProtocolTurn] = []
            turn_idx = 0
            for msg_i, msg in enumerate(messages):
                if not isinstance(msg, Mapping):
                    continue
                role = str(msg.get("role") or msg.get("speaker") or "").strip().lower()
                if role != "user":
                    continue
                ref_reply: str | None = None
                if msg_i + 1 < len(messages) and isinstance(messages[msg_i + 1], Mapping):
                    nxt = messages[msg_i + 1]
                    nxt_role = str(nxt.get("role") or nxt.get("speaker") or "").strip().lower()
                    if nxt_role in {"explainer", "expert", "assistant", "agent"}:
                        ref_reply = str(nxt.get("message") or nxt.get("content") or "")
                raw_tool = msg.get("tool") or msg.get("expected_tool")
                turns.append(
                    ProtocolTurn(
                        turn_index=turn_idx,
                        user_message=str(msg.get("message") or msg.get("content") or ""),
                        expected_tool_raw=str(raw_tool) if raw_tool is not None else None,
                        expected_tools=normalize_expected_tools(raw_tool)
                        if raw_tool is not None
                        else frozenset(),
                        instance_input=msg.get("input"),
                        reference_response=ref_reply,
                    )
                )
                turn_idx += 1
            if turns:
                items.append(
                    ProtocolDialogue(
                        item_id=f"dlg_{stem}_{dlg_i}",
                        level="dialogue",
                        source_file=path.name,
                        category=stem,
                        turns=tuple(turns),
                    )
                )
    return items


def load_protocol_dataset(
    level: Literal["single-turn", "multi-turn", "dialogue", "all"],
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    limit: int | None = None,
    parsing_only: bool = False,
) -> list[ProtocolDialogue]:
    """Load one or all levels of the SimXAI evaluation protocol."""
    items: list[ProtocolDialogue] = []
    if level in {"single-turn", "all"}:
        items.extend(load_single_turn_dataset(data_dir))
    if level in {"multi-turn", "all"}:
        items.extend(load_multi_turn_dataset(data_dir))
    if level in {"dialogue", "all"}:
        items.extend(load_dialogue_dataset(data_dir, parsing_only=parsing_only))
    if limit is not None and limit >= 0:
        return items[:limit]
    return items


def _parse_optional_binary(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    if text in {"1", "1.0", "true", "yes"}:
        return 1
    if text in {"0", "0.0", "false", "no"}:
        return 0
    return None


def _extract_tool_names_from_text(tool_responses: str) -> tuple[str, ...]:
    """Parse tool names from upstream ``tool_responses`` strings like ``get_prediction:...``."""
    names: list[str] = []
    for line in (tool_responses or "").splitlines():
        stripped = line.strip()
        if not stripped or ":" not in stripped:
            continue
        candidate = stripped.split(":", 1)[0].strip()
        if candidate and candidate.replace("_", "").isalnum() and candidate not in names:
            names.append(candidate)
    return tuple(names)


def load_offline_records(path: Path) -> list[OfflineTurnRecord]:
    """Load recorded dialogue turns from a CSV or JSON file for offline evaluation.

    Supports:
    - Upstream ``human_label_context_faithfulness.csv`` (with optional human ground-truth columns)
    - Upstream ``Sentiment_parsing_human.csv`` (``question``, ``agent_response``, ``expected_tool``)
    - JSON exports produced by ``SimXAIEvaluator`` (list of turn dicts or ``{"turns": [...]}``)
    """
    path = Path(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("turns", []) if isinstance(payload, Mapping) else payload
        records: list[OfflineTurnRecord] = []
        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                continue
            tools_raw = row.get("agent_tools") or ()
            if isinstance(tools_raw, str):
                tools = tuple(t.strip() for t in tools_raw.split(",") if t.strip())
            else:
                tools = tuple(str(t) for t in tools_raw if t)
            records.append(
                OfflineTurnRecord(
                    row_index=idx,
                    dialogue_id=str(row.get("dialogue_id") or "dialogue_0"),
                    turn_index=int(row.get("turn_index", idx)),
                    user_question=str(row.get("user_question") or row.get("question") or ""),
                    tool_responses=str(row.get("tool_responses") or ""),
                    agent_response=str(row.get("agent_response") or ""),
                    agent_tools=tools,
                    expected_tool_raw=(
                        str(row["expected_tool"]) if row.get("expected_tool") is not None else None
                    ),
                    human_faithfulness=(
                        str(row["human_faithfulness"]).strip().lower()
                        if row.get("human_faithfulness")
                        else None
                    ),
                    human_context_relevant=_parse_optional_binary(
                        row.get("human_context_relevant")
                    ),
                    human_context_coherent=_parse_optional_binary(
                        row.get("human_context_coherent")
                    ),
                )
            )
        return records

    records = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            user_q = (row.get("user_question") or row.get("question") or "").strip()
            tool_resp = (row.get("tool_responses") or "").strip()
            agent_resp = (row.get("agent_response") or "").strip()
            agent_tool_col = (row.get("agent_tool") or row.get("agent_tools") or "").strip()
            if agent_tool_col:
                agent_tools = tuple(t.strip() for t in agent_tool_col.split(",") if t.strip())
            else:
                agent_tools = _extract_tool_names_from_text(tool_resp)

            human_faith_raw = (row.get("annotation") or row.get("human_faithfulness") or "").strip()
            human_faith = human_faith_raw.lower() if human_faith_raw else None
            human_ctx_rel = _parse_optional_binary(
                row.get("context relevant")
                if "context relevant" in row
                else row.get("human_context_relevant")
            )
            human_ctx_coh = _parse_optional_binary(
                row.get("context coherent")
                if "context coherent" in row
                else row.get("human_context_coherent")
            )
            expected_tool = (row.get("expected_tool") or "").strip() or None
            dlg_id = (row.get("dialogue_id") or "dialogue_0").strip() or "dialogue_0"
            turn_idx = int(row["turn_index"]) if (row.get("turn_index") or "").isdigit() else idx
            records.append(
                OfflineTurnRecord(
                    row_index=idx,
                    dialogue_id=dlg_id,
                    turn_index=turn_idx,
                    user_question=user_q,
                    tool_responses=tool_resp,
                    agent_response=agent_resp,
                    agent_tools=agent_tools,
                    expected_tool_raw=expected_tool,
                    human_faithfulness=human_faith,
                    human_context_relevant=human_ctx_rel,
                    human_context_coherent=human_ctx_coh,
                )
            )
    return records
