"""Pass three of the question drafting: unanswerable questions only, with absent entity names."""

import pytest

from langfuse_eval import cli
from langfuse_eval.rag_retrieval.authoring import DocumentText
from langfuse_eval.rag_retrieval.drafting import (
    ENTITY_POOL,
    Quotas,
    absent_entities,
    pass_three_quotas,
    single_prompt,
    windows_for,
)

MARKDOWN = "".join(
    f"<!-- page {page} -->\n\n# {page} Section {page}\n\nBody text of page {page} is here.\n\n"
    for page in range(1, 13)
)


def test_pass_three_plans_only_unanswerable_questions_and_offers_the_absent_names():
    quotas = pass_three_quotas(["Caltech-101", "Places365"], per_window=5)

    plan = quotas.plan()

    assert plan.count("\n") == 0
    assert '5 of type "unanswerable"' in plan
    assert "Caltech-101, Places365" in plan
    assert "factual" not in plan and "table" not in plan and "multi_section" not in plan


def test_pass_three_prompt_asks_for_unanswerable_questions_only():
    window = windows_for(DocumentText.from_markdown("gradcam.pdf", MARKDOWN))[0]

    body = single_prompt(window, pass_three_quotas(["Caltech-101"]))[1]["content"]

    assert '"unanswerable"' in body
    assert '"factual"' not in body
    assert "Caltech-101" in body


def test_the_default_plan_is_unchanged_for_the_earlier_passes():
    plan = Quotas().plan()

    assert '6 of type "factual"' in plan
    assert "at least two specific things" not in plan


def test_absent_entities_keeps_only_names_without_a_distinctive_word_in_the_corpus():
    corpus = "The Caltech benchmark and the stanford lab report results for ImageNet."

    absent = absent_entities(
        corpus, pool=("Caltech-101", "Stanford Cars", "Places365", "Fashion-MNIST")
    )

    assert absent == ("Places365", "Fashion-MNIST")


def test_the_default_pool_names_are_absent_from_an_unrelated_text():
    assert absent_entities("Plain text about nothing in particular.") == ENTITY_POOL


def test_pass_three_is_a_separate_option_from_pass_two():
    parser = cli.build_parser()

    args = parser.parse_args(["rag-retrieval", "draft-questions", "--pass-three"])
    assert args.pass_three is True
    assert args.pass_two is False

    with pytest.raises(SystemExit):
        parser.parse_args(["rag-retrieval", "draft-questions", "--pass-two", "--pass-three"])
