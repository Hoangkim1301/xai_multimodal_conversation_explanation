"""Question candidates: gold spans from the parsed markdown, and the candidate validator."""

from langfuse_eval.rag_retrieval.authoring import (
    CandidateInput,
    DocumentText,
    EvidenceQuote,
    gold_for_quote,
    validate_candidate,
)

MARKDOWN = (
    "<!-- page 1 -->\n\n"
    "# 1 Introduction\n\n"
    "The warm-up lasts for fifteen minutes before any calibration run starts.\n\n"
    "<!-- page 2 -->\n\n"
    "# 2 Calibration\n\n"
    "## 2.1 Warm-up\n\n"
    "Keep the sensor powered for ten minutes before the first reading is taken.\n\n"
    "## 2.2 Reference salt test\n\n"
    "The salt test takes about two hours in a sealed chamber at room temperature.\n\n"
    "| Quantity | Range |\n"
    "| --- | --- |\n"
    "| Humidity | 10 to 90 percent |\n"
    "| Temperature | -20 to 60 C |\n"
)


KEEP = "Keep the sensor powered for ten minutes before the first reading is taken."
SALT = "The salt test takes about two hours in a sealed chamber at room temperature."


def _doc(name="handbook.pdf", text=MARKDOWN):
    return DocumentText.from_markdown(name, text)


def _candidate(**overrides):
    base = {
        "question": "How long does the warm-up last before calibration?",
        "type": "factual",
        "evidence": [
            EvidenceQuote(
                document="handbook.pdf",
                quote=KEEP,
            )
        ],
        "drafted_by": "test-model",
    }
    base.update(overrides)
    return CandidateInput(**base)


def test_gold_span_takes_the_page_and_the_section_path_of_the_quote():
    doc = _doc()

    span = gold_for_quote(doc, KEEP)

    assert span.document == "handbook.pdf"
    assert (span.page_start, span.page_end) == (2, 2)
    assert span.section_prefix == "2 Calibration > 2.1 Warm-up"


def test_a_quote_on_page_one_takes_the_heading_above_it():
    doc = _doc()

    span = gold_for_quote(doc, "The warm-up lasts for fifteen minutes before any calibration run")

    assert (span.page_start, span.page_end) == (1, 1)
    assert span.section_prefix == "1 Introduction"


def test_a_quote_inside_a_table_keeps_its_section_and_page():
    doc = _doc()

    span = gold_for_quote(doc, "| Humidity | 10 to 90 percent |")

    assert (span.page_start, span.page_end) == (2, 2)
    assert span.section_prefix == "2 Calibration > 2.2 Reference salt test"


def test_a_quote_that_is_not_verbatim_in_the_document_is_rejected():
    verdict = validate_candidate(
        _candidate(
            evidence=[
                EvidenceQuote(
                    document="handbook.pdf",
                    quote=KEEP.replace("ten", "10"),
                )
            ]
        ),
        {"handbook.pdf": _doc()},
    )

    assert not verdict.ok
    assert any("not found verbatim" in reason for reason in verdict.reasons)


def test_a_valid_factual_candidate_passes_and_gets_its_gold_spans():
    verdict = validate_candidate(_candidate(), {"handbook.pdf": _doc()}, closed_book=None)

    assert verdict.ok, verdict.reasons
    assert [g.page_start for g in verdict.gold] == [2]


def test_a_document_without_page_markers_cannot_resolve_gold():
    plain = DocumentText.from_markdown(
        "handbook.pdf", "# A\n\nKeep the sensor powered for ten minutes before the first reading."
    )

    verdict = validate_candidate(
        _candidate(
            evidence=[
                EvidenceQuote(
                    document="handbook.pdf",
                    quote="Keep the sensor powered for ten minutes before the first reading.",
                )
            ]
        ),
        {"handbook.pdf": plain},
    )

    assert not verdict.ok
    assert any("gold" in reason for reason in verdict.reasons)


def test_a_table_question_needs_table_rows_in_its_evidence():
    verdict = validate_candidate(
        _candidate(
            type="table",
            question="What humidity range does the sensor measure?",
            evidence=[
                EvidenceQuote(
                    document="handbook.pdf",
                    quote=SALT,
                )
            ],
        ),
        {"handbook.pdf": _doc()},
    )

    assert not verdict.ok
    assert any("table" in reason for reason in verdict.reasons)


def test_a_table_question_with_table_rows_passes():
    verdict = validate_candidate(
        _candidate(
            type="table",
            question="What humidity range does the sensor measure?",
            evidence=[
                EvidenceQuote(
                    document="handbook.pdf",
                    quote="| Humidity | 10 to 90 percent |\n| Temperature | -20 to 60 C |",
                )
            ],
        ),
        {"handbook.pdf": _doc()},
    )

    assert verdict.ok, verdict.reasons


def test_a_multi_section_question_needs_two_sections():
    verdict = validate_candidate(
        _candidate(
            type="multi_section",
            question="How long should the warm-up run and how long does the salt test take?",
            evidence=[
                EvidenceQuote(
                    document="handbook.pdf",
                    quote=KEEP,
                ),
                EvidenceQuote(
                    document="handbook.pdf",
                    quote=SALT,
                ),
            ],
        ),
        {"handbook.pdf": _doc()},
    )

    assert verdict.ok, verdict.reasons
    assert {g.section_prefix for g in verdict.gold} == {
        "2 Calibration > 2.1 Warm-up",
        "2 Calibration > 2.2 Reference salt test",
    }


def test_a_cross_document_question_needs_two_documents():
    verdict = validate_candidate(
        _candidate(type="cross_document", question="How often is the data sent to the cloud?"),
        {"handbook.pdf": _doc()},
    )

    assert not verdict.ok
    assert any("two documents" in reason for reason in verdict.reasons)


def test_a_question_that_copies_its_evidence_is_rejected():
    verdict = validate_candidate(
        _candidate(question=KEEP[:-1] + ", what happens?"),
        {"handbook.pdf": _doc()},
    )

    assert not verdict.ok
    assert any("copies" in reason for reason in verdict.reasons)


def test_a_closed_book_answer_that_matches_the_evidence_is_trivially_answerable():
    verdict = validate_candidate(
        _candidate(question="How long should the sensor stay powered before a first reading?"),
        {"handbook.pdf": _doc()},
        closed_book=lambda question: (
            "Keep it powered for ten minutes before the first reading is taken."
        ),
    )

    assert not verdict.ok
    assert any("trivially answerable" in reason for reason in verdict.reasons)


def test_a_closed_book_refusal_passes_the_trivial_check():
    verdict = validate_candidate(
        _candidate(question="How long should the sensor stay powered before a first reading?"),
        {"handbook.pdf": _doc()},
        closed_book=lambda question: "CANNOT: the document is needed.",
    )

    assert verdict.ok, verdict.reasons


def test_an_unanswerable_question_whose_key_terms_are_in_the_corpus_is_rejected():
    verdict = validate_candidate(
        _candidate(
            type="unanswerable",
            question="What salt test chamber humidity is recommended for the sensor?",
            evidence=[],
        ),
        {"handbook.pdf": _doc()},
    )

    assert not verdict.ok
    assert any("key terms" in reason for reason in verdict.reasons)


def test_an_unanswerable_question_about_absent_terms_passes_and_has_no_gold():
    verdict = validate_candidate(
        _candidate(
            type="unanswerable",
            question="What battery capacity in milliampere hours does the gateway have?",
            evidence=[],
        ),
        {"handbook.pdf": _doc()},
    )

    assert verdict.ok, verdict.reasons
    assert verdict.gold == []
