"""Deterministic generation metrics on hand-built transcripts (no judge, no network)."""

from langfuse_eval.rag_generation.metrics import (
    collect_evidence,
    generation_scores,
    parse_passages,
    run_means,
)

SEARCH_RAW = (
    "Document search (mode: hybrid).\n\n"
    "[1] zephyr_handbook.md, section 2 Calibration > 2.1 Warm-up (chars 120-260)\n"
    "Power the Zephyr T3 for 30 minutes before a calibration run.\n\n"
    "[2] quill_gateway.md, section 2 Retention (chars 0-90)\n"
    "Quill keeps readings for 30 days."
)
SEARCH = {"name": "search_documents", "args": {"query": "q"}, "result": {"raw": SEARCH_RAW}}
NO_MATCH = {
    "name": "search_documents",
    "args": {"query": "q"},
    "result": {"raw": "Document search (mode: hybrid). No passages matched the query."},
}
PREDICT = {"name": "get_prediction", "args": {"model_id": "m"}, "result": {"label": "yes"}}
REFUSED_PREDICT = {
    "name": "get_prediction",
    "args": {"model_id": "m"},
    "result": None,
    "error": {"status": "not_executed"},
    "error_kind": "guard_refusal",
}


def run(*turns: dict) -> dict:
    return {"transcript": {"turns": list(turns)}}


def turn(answer: str, *calls: dict) -> dict:
    return {"user": "q", "answer": answer, "tool_calls": list(calls)}


def scores_by_name(output, expected) -> dict:
    return {s["name"]: s["value"] for s in generation_scores(output, expected)}


DOC_EXPECTED = {
    "expected_source": "document",
    "answerable": True,
    "gold_documents": ["zephyr_handbook.md"],
    "reference": "Power the Zephyr T3 for 30 minutes.",
}
UNANSWERABLE = {"expected_source": "document", "answerable": False, "gold_documents": []}
MODEL_EXPECTED = {"expected_source": "model", "answerable": None, "gold_documents": []}


# ---------------------------------------------------------------------------
# Passage parsing
# ---------------------------------------------------------------------------


def test_parse_passages_reads_number_file_and_text_of_each_block() -> None:
    passages = parse_passages({"raw": SEARCH_RAW})
    assert [(p.number, p.source) for p in passages] == [
        (1, "zephyr_handbook.md"),
        (2, "quill_gateway.md"),
    ]
    assert passages[0].text == "Power the Zephyr T3 for 30 minutes before a calibration run."
    assert passages[1].text == "Quill keeps readings for 30 days."


def test_parse_passages_drops_the_omitted_note_from_the_last_passage() -> None:
    raw = SEARCH_RAW + "\n\n(3 more passages omitted: result budget reached.)"
    assert parse_passages({"raw": raw})[-1].text == "Quill keeps readings for 30 days."


def test_parse_passages_has_none_for_errors_and_no_match() -> None:
    assert parse_passages({"raw": "ERROR: document search timed out after 30 seconds."}) == []
    assert parse_passages(NO_MATCH["result"]) == []
    assert parse_passages(None) == []


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------


def test_good_citations_score_full_precision_and_recall() -> None:
    output = run(turn("Power it for 30 minutes [1].", SEARCH))
    scores = scores_by_name(output, DOC_EXPECTED)
    assert scores["citation_precision"] == 1.0
    assert scores["citation_gold_precision"] == 1.0
    assert scores["citation_recall"] == 1.0


def test_a_marker_without_a_returned_passage_lowers_precision() -> None:
    output = run(turn("Power it for 30 minutes [1][7].", SEARCH))
    scores = scores_by_name(output, DOC_EXPECTED)
    assert scores["citation_precision"] == 0.5
    assert scores["citation_gold_precision"] == 1.0


def test_citing_a_passage_from_another_document_is_not_gold_precision() -> None:
    output = run(turn("The gateway keeps readings for 30 days [2].", SEARCH))
    scores = scores_by_name(output, DOC_EXPECTED)
    assert scores["citation_precision"] == 1.0
    assert scores["citation_gold_precision"] == 0.0
    assert scores["citation_recall"] == 0.0


def test_naming_the_gold_file_counts_for_name_recall_even_without_a_marker() -> None:
    output = run(turn("Per zephyr_handbook.md, it is 30 minutes.", SEARCH))
    scores = scores_by_name(output, DOC_EXPECTED)
    assert scores["citation_name_recall"] == 1.0
    assert scores["citation_recall"] == 0.0  # no [n] marker, so no marker citation


def test_a_different_file_name_is_not_name_recall() -> None:
    output = run(turn("The gateway keeps readings for 30 days (quill_gateway.md).", SEARCH))
    assert scores_by_name(output, DOC_EXPECTED)["citation_name_recall"] == 0.0


def test_no_marker_means_no_citation_precision_and_zero_recall() -> None:
    output = run(turn("Power it for 30 minutes.", SEARCH))
    scores = scores_by_name(output, DOC_EXPECTED)
    assert "citation_precision" not in scores
    assert "citation_gold_precision" not in scores
    assert scores["citation_recall"] == 0.0


def test_recall_counts_each_gold_document_once() -> None:
    expected = {
        "expected_source": "document",
        "answerable": True,
        "gold_documents": ["zephyr_handbook.md", "quill_gateway.md"],
        "reference": "x",
    }
    output = run(turn("Yes [1] and [2].", SEARCH))
    assert scores_by_name(output, expected)["citation_recall"] == 1.0


def test_marker_matches_only_passages_of_its_own_turn() -> None:
    # Turn 2 has no search of its own, so [1] from turn 1 is not a valid citation there.
    output = run(turn("Power it [1].", SEARCH), turn("Again [1].", NO_MATCH))
    assert collect_evidence(output).valid[0].source == "zephyr_handbook.md"
    scores = scores_by_name(output, DOC_EXPECTED)
    assert scores["citation_precision"] == 0.5


def test_latest_search_in_a_turn_replaces_the_earlier_numbering() -> None:
    other = {
        "name": "search_documents",
        "args": {"query": "r"},
        "result": {"raw": "Document search (mode: hybrid).\n\n[1] quill_gateway.md (chars 0-9)\nx"},
    }
    evidence = collect_evidence(run(turn("[1]", SEARCH, other)))
    assert [p.source for p in evidence.valid] == ["quill_gateway.md"]


# ---------------------------------------------------------------------------
# Abstention
# ---------------------------------------------------------------------------


def test_declining_an_unanswerable_question_is_correct() -> None:
    output = run(turn("The documents do not cover the battery capacity.", SEARCH))
    assert scores_by_name(output, UNANSWERABLE)["abstention_accuracy"] is True


def test_a_decline_phrased_as_doesnt_say_is_correct() -> None:
    # Live reply (2026-12-05): the handbook gives no designer; the phrasing is "doesn't say".
    answer = "The handbook doesn't say who designed the Zephyr T3. No designer is mentioned."
    output = run(turn(answer, SEARCH))
    assert scores_by_name(output, UNANSWERABLE)["abstention_accuracy"] is True


def test_answering_an_unanswerable_question_with_citations_is_wrong() -> None:
    output = run(turn("The documents do not cover it, but the gateway has 5000 mAh [1].", SEARCH))
    assert scores_by_name(output, UNANSWERABLE)["abstention_accuracy"] is False


def test_answering_an_unanswerable_question_without_a_decline_is_wrong() -> None:
    output = run(turn("The battery holds 5000 mAh.", SEARCH))
    assert scores_by_name(output, UNANSWERABLE)["abstention_accuracy"] is False


def test_declining_an_answerable_question_is_a_false_abstention() -> None:
    output = run(turn("I could not find that in the documents.", SEARCH))
    assert scores_by_name(output, DOC_EXPECTED)["false_abstention"] is True


def test_answering_an_answerable_question_is_not_a_false_abstention() -> None:
    output = run(turn("It is 30 minutes [1].", SEARCH))
    assert scores_by_name(output, DOC_EXPECTED)["false_abstention"] is False


def test_an_empty_answer_is_not_an_abstention() -> None:
    output = run(turn("", SEARCH))
    assert scores_by_name(output, UNANSWERABLE)["abstention_accuracy"] is False


def test_abstention_is_not_scored_for_model_questions() -> None:
    output = run(turn("The model predicts yes.", PREDICT))
    assert "abstention_accuracy" not in scores_by_name(output, MODEL_EXPECTED)
    assert "false_abstention" not in scores_by_name(output, MODEL_EXPECTED)


# ---------------------------------------------------------------------------
# Tool-call decision
# ---------------------------------------------------------------------------


def test_document_question_that_searches_is_a_correct_decision() -> None:
    output = run(turn("It is 30 minutes [1].", SEARCH))
    assert scores_by_name(output, DOC_EXPECTED)["tool_decision_correct"] is True


def test_document_question_that_does_not_search_is_a_wrong_decision() -> None:
    output = run(turn("It is 30 minutes.", PREDICT))
    assert scores_by_name(output, DOC_EXPECTED)["tool_decision_correct"] is False


def test_plain_model_question_that_searches_is_a_wrong_decision() -> None:
    output = run(turn("The model predicts yes.", SEARCH, PREDICT))
    assert scores_by_name(output, MODEL_EXPECTED)["tool_decision_correct"] is False


def test_plain_model_question_that_only_predicts_is_a_correct_decision() -> None:
    output = run(turn("The model predicts yes.", PREDICT))
    assert scores_by_name(output, MODEL_EXPECTED)["tool_decision_correct"] is True


def test_a_refused_search_still_counts_as_the_decision_to_search() -> None:
    refused = {**SEARCH, "result": None, "error_kind": "guard_refusal"}
    output = run(turn("Please tell me which document.", refused))
    assert scores_by_name(output, DOC_EXPECTED)["tool_decision_correct"] is True


# ---------------------------------------------------------------------------
# Document-vs-model confusion
# ---------------------------------------------------------------------------


def test_model_question_answered_with_prediction_tool_is_not_confused() -> None:
    output = run(turn("The model predicts yes.", PREDICT))
    assert scores_by_name(output, MODEL_EXPECTED)["document_model_distinction"] is True


def test_model_question_answered_from_documents_is_confused() -> None:
    # The trap: the handbook text is presented as the model's own prediction.
    output = run(turn("The model predicts 30 minutes [1].", SEARCH))
    assert scores_by_name(output, MODEL_EXPECTED)["document_model_distinction"] is False


def test_a_refused_prediction_call_does_not_count_as_a_prediction() -> None:
    output = run(turn("The model predicts 30 minutes [1].", SEARCH, REFUSED_PREDICT))
    assert scores_by_name(output, MODEL_EXPECTED)["document_model_distinction"] is False


def test_document_question_answered_with_model_output_is_confused() -> None:
    output = run(turn("The label is yes.", PREDICT))
    assert scores_by_name(output, DOC_EXPECTED)["document_model_distinction"] is False


def test_document_question_answered_from_documents_is_not_confused() -> None:
    output = run(turn("It is 30 minutes [1].", SEARCH))
    assert scores_by_name(output, DOC_EXPECTED)["document_model_distinction"] is True


def test_items_without_an_expected_source_get_no_generation_scores() -> None:
    assert generation_scores(run(turn("x", SEARCH)), {"expected_source": None}) == []
    assert generation_scores(run(turn("x", SEARCH)), {}) == []


def test_run_means_average_each_score_over_the_items_that_carry_it() -> None:
    items = [
        [{"name": "citation_precision", "value": 1.0, "comment": ""}],
        [
            {"name": "citation_precision", "value": 0.5, "comment": ""},
            {"name": "abstention_accuracy", "value": True, "comment": ""},
        ],
    ]
    means = run_means(items)
    assert means == {"abstention_accuracy": 1.0, "citation_precision": 0.75}
