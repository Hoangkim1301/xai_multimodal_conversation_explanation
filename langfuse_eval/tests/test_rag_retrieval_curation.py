"""Drafting helpers, candidate selection, the questions file, and the verification sheet."""

import pytest

from langfuse_eval.rag_retrieval.authoring import DocumentText
from langfuse_eval.rag_retrieval.curation import (
    apply_sheet,
    assign_ids,
    dump_questions,
    read_sheet,
    select_questions,
    validate_drafts,
    verification_sheet,
    verified_share,
)
from langfuse_eval.rag_retrieval.drafting import (
    Quotas,
    draft_single,
    parse_draft_reply,
    windows_for,
)
from langfuse_eval.rag_retrieval.questions import load_questions

MARKDOWN = "".join(
    f"<!-- page {page} -->\n\n# {page} Section {page}\n\nBody text of page {page} is here.\n\n"
    for page in range(1, 31)
)


def _document():
    return DocumentText.from_markdown("shap.pdf", MARKDOWN)


def test_windows_split_a_document_into_consecutive_page_ranges_with_their_markers():
    windows = windows_for(_document(), pages_per_window=12)

    assert [(w.first_page, w.last_page) for w in windows] == [(1, 10), (11, 20), (21, 30)]
    assert windows[1].text.startswith("<!-- page 11 -->")
    assert "<!-- page 21 -->" not in windows[1].text


def test_a_document_without_markers_cannot_be_windowed():
    with pytest.raises(ValueError, match="page markers"):
        windows_for(DocumentText.from_markdown("x.pdf", "# A\n\nText."))


def test_the_reply_parser_strips_thinking_and_code_fences():
    reply = (
        "<think>plan the questions</think>\n```json\n"
        '[{"question": "Q?", "type": "factual", "evidence": []}]\n```'
    )

    assert parse_draft_reply(reply) == [{"question": "Q?", "type": "factual", "evidence": []}]


def test_a_reply_without_an_array_is_an_error():
    with pytest.raises(ValueError, match="JSON array"):
        parse_draft_reply("I could not do it.")


def test_a_single_window_draft_attaches_its_document_to_each_quote():
    window = windows_for(_document())[0]

    def chat(messages):
        return (
            '[{"question": "What is on page one?", "type": "factual", '
            '"evidence": [{"quote": "Body text of page 1 is here."}]}]'
        )

    drafts = draft_single(window, Quotas(), chat)

    assert drafts[0]["evidence"] == [
        {"document": "shap.pdf", "quote": "Body text of page 1 is here."}
    ]
    assert drafts[0]["window"] == "shap.pdf:1-10"


def _accepted(question_type, index, shared_question=False):
    quote = f"Body text of page {index} is here."
    question = f"What does page {index} of the section say?"
    evidence = [{"document": "shap.pdf", "quote": quote}] if question_type != "unanswerable" else []
    return {
        "question": question,
        "type": question_type,
        "evidence": evidence,
        "gold": []
        if question_type == "unanswerable"
        else [{"document": "shap.pdf", "page_start": 1, "page_end": 1}],
        "drafted_by": "test-model",
        "window": "shap.pdf:1-10",
    }


def test_selection_takes_the_target_share_per_type_with_a_fixed_seed():
    pool = []
    for question_type in ("factual", "table", "multi_section", "cross_document", "unanswerable"):
        pool.extend(_accepted(question_type, index) for index in range(1, 80))

    first, shortfall = select_questions(pool, total=135)
    second, _ = select_questions(pool, total=135)

    counts = {}
    for entry in first:
        counts[entry["type"]] = counts.get(entry["type"], 0) + 1
    assert counts == {
        "factual": 61,
        "table": 20,
        "multi_section": 20,
        "cross_document": 14,
        "unanswerable": 20,
    }
    assert shortfall == {}
    assert first == second


def test_a_short_type_is_reported_as_a_shortfall():
    pool = [_accepted("table", i) for i in range(1, 3)]

    picked, shortfall = select_questions(pool, total=135)

    assert shortfall["table"] == 20 - 2
    assert len([p for p in picked if p["type"] == "table"]) == 2


def test_validate_drafts_rejects_a_quote_that_is_not_in_the_document():
    drafts = [
        {
            "question": "What is on page one?",
            "type": "factual",
            "evidence": [
                {"document": "shap.pdf", "quote": "This sentence is not in the paper at all."}
            ],
        },
        {
            "question": "What is on page two?",
            "type": "factual",
            "evidence": [{"document": "shap.pdf", "quote": "Body text of page 2 is here."}],
        },
    ]

    accepted, rejected = validate_drafts(drafts, {"shap.pdf": _document()}, drafted_by="m")

    assert [a["question"] for a in accepted] == ["What is on page two?"]
    assert rejected[0]["reasons"] == ["evidence quote not found verbatim in shap.pdf"]
    assert accepted[0]["gold"][0]["page_start"] == 2


def test_validate_drafts_rejects_duplicate_questions():
    draft = {
        "question": "What is on page two?",
        "type": "factual",
        "evidence": [{"document": "shap.pdf", "quote": "Body text of page 2 is here."}],
    }

    accepted, rejected = validate_drafts(
        [draft, dict(draft)], {"shap.pdf": _document()}, drafted_by="m"
    )

    assert len(accepted) == 1
    assert rejected[0]["reasons"] == ["duplicate question"]


def test_the_questions_file_round_trips_through_the_loader(tmp_path):
    entries = [_accepted("factual", 2), _accepted("unanswerable", 5)]
    questions = assign_ids(entries)
    path = tmp_path / "questions.yaml"
    path.write_text(dump_questions(questions), encoding="utf-8")

    loaded = load_questions(path)

    assert [q.id for q in loaded] == ["fact-001", "unans-001"]
    assert loaded[0].verified is False
    assert loaded[0].evidence[0].document == "shap.pdf"
    assert loaded[1].gold == []


def test_the_sheet_lists_each_type_and_read_back_ticks_set_verified(tmp_path):
    questions = assign_ids(
        [
            _accepted(t, i)
            for t in ("factual", "table", "multi_section", "cross_document", "unanswerable")
            for i in range(1, 12)
        ]
    )
    sheet = verification_sheet(questions)
    sampled = [line for line in sheet.splitlines() if line.startswith("### ")]
    assert len(sampled) == 40

    first_id = sampled[0].split("`")[1]
    second_id = sampled[1].split("`")[1]
    marked = []
    current = None
    for line in sheet.splitlines():
        if line.startswith("### "):
            current = line.split("`")[1]
        if line == "- [ ] correct  [ ] wrong  [ ] ambiguous" and current in (first_id, second_id):
            if current == first_id:
                line = "- [x] correct  [ ] wrong  [ ] ambiguous"
            else:
                line = "- [ ] correct  [x] wrong  [ ] ambiguous"
        marked.append(line)
    verdicts = read_sheet("\n".join(marked))

    assert verdicts == {first_id: "correct", second_id: "wrong"}
    updated, unknown = apply_sheet(questions, verdicts)
    assert unknown == []
    share = verified_share(updated)
    assert share["verified"] == 1
    assert share["total"] == 55
    assert share["per_type"]["factual"]["total"] == 11


def test_a_sheet_block_with_two_ticks_is_refused():
    text = "### 1. `fact-001`\n\n- [x] correct  [x] wrong  [ ] ambiguous\n"

    with pytest.raises(ValueError, match="more than one"):
        read_sheet(text)


def test_an_unknown_id_in_the_sheet_is_reported():
    questions = assign_ids([_accepted("factual", 2)])

    _, unknown = apply_sheet(questions, {"fact-999": "correct"})

    assert unknown == ["fact-999"]


def test_a_rebuild_keeps_existing_ids_and_numbers_new_questions_after_them():
    first = assign_ids([_accepted("unanswerable", 5), _accepted("unanswerable", 6)])
    first = [q.model_copy(update={"verified": True}) if q.id == "unans-002" else q for q in first]
    existing = {q.question: q for q in first}

    rebuilt = assign_ids(
        [_accepted("unanswerable", 3), _accepted("unanswerable", 5), _accepted("unanswerable", 6)],
        existing,
    )

    ids = {q.question: q.id for q in rebuilt}
    assert ids["What does page 5 of the section say?"] == "unans-001"
    assert ids["What does page 6 of the section say?"] == "unans-002"
    assert ids["What does page 3 of the section say?"] == "unans-003"
    assert {q.id: q.verified for q in rebuilt} == {
        "unans-001": False,
        "unans-002": True,
        "unans-003": False,
    }
