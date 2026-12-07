"""MMDocRAG generation scoring (issue #260, phase B): dataset items, transcripts, scores, report.

No network and no agent: the agent records are hand-written in the driver's shape, the judges are
fakes, and the Langfuse client is a recording fake.
"""

import hashlib
import json
from types import SimpleNamespace

import pytest

from langfuse_eval.rag_generation import mmdocrag
from langfuse_eval.rag_generation import mmdocrag_gallery as gallery
from langfuse_eval.rag_generation import mmdocrag_gallery_templates as templates
from langfuse_eval.rag_generation import mmdocrag_ragas as ragas_mod
from langfuse_eval.rag_generation.metrics import generation_scores
from langfuse_eval.rag_retrieval.questions import GoldSpanModel, Question

RESULT_TEXT = "Document search (mode: hybrid).\n\n[1] report-a.pdf (chars 0-10)\nAlpha beta."


def _question(**overrides):
    fields = {
        "id": "mmdoc-0007",
        "question": "What is alpha?",
        "type": "table",
        "gold": [GoldSpanModel(document="report-a.pdf", page_start=2, page_end=2)],
        "reference": "Alpha",
    }
    fields.update(overrides)
    return Question(**fields)


def _record(**overrides):
    record = {
        "question_id": "mmdoc-0007",
        "type": "table",
        "question": "What is alpha?",
        "status": "ok",
        "error": None,
        "elapsed_s": 10.0,
        "retrieval_s": 2.0,
        "answer": "Alpha is beta [1].",
        "searches": [
            {
                "query": "alpha",
                "chunks": [],
                "shown": 1,
                "error": None,
                "retrieval_ms": 2000.0,
                "result_text": RESULT_TEXT,
            }
        ],
        "usage": {"input_tokens": 250, "output_tokens": 50, "llm_calls": 2, "reported": True},
    }
    record.update(overrides)
    return record


# ----- dataset items ---------------------------------------------------------------------------


def test_dataset_item_has_its_own_prefix_and_the_gold_answer_as_expected_output():
    item = mmdocrag.dataset_item(_question())

    assert item["id"] == "rag-generation-mmdoc-0007"
    assert item["input"] == {"turns": [{"text": "What is alpha?", "attachments": []}]}
    assert item["expected_output"] == {
        "expected_source": "document",
        "answerable": True,
        "gold_documents": ["report-a.pdf"],
        "reference": "Alpha",
    }
    assert item["metadata"]["question_id"] == "mmdoc-0007"
    assert item["metadata"]["type"] == "table"


def test_dataset_name_is_a_new_generation_dataset():
    assert mmdocrag.DATASET_NAME == "simxai/rag-generation-mmdocrag"


def test_sync_creates_the_dataset_when_missing_and_upserts_one_item_per_question():
    class FakeClient:
        def __init__(self):
            self.created = []
            self.items = []

        def get_dataset(self, name):
            raise LookupError(name)

        def create_dataset(self, **kwargs):
            self.created.append(kwargs["name"])

        def create_dataset_item(self, **kwargs):
            self.items.append(kwargs)

    client = FakeClient()
    count = mmdocrag.sync_dataset(client, [_question(), _question(id="mmdoc-0008")])

    assert count == 2
    assert client.created == ["simxai/rag-generation-mmdocrag"]
    assert [item["id"] for item in client.items] == [
        "rag-generation-mmdoc-0007",
        "rag-generation-mmdoc-0008",
    ]
    assert client.items[0]["expected_output"]["reference"] == "Alpha"


# ----- transcript and efficiency ---------------------------------------------------------------


def test_transcript_output_has_the_simxai_transcript_shape_with_the_tool_text_as_result():
    output = mmdocrag.transcript_output(_record())

    (turn,) = output["transcript"]["turns"]
    assert turn["user"] == "What is alpha?"
    assert turn["answer"] == "Alpha is beta [1]."
    (call,) = turn["tool_calls"]
    assert call["name"] == "search_documents"
    assert call["result"] == RESULT_TEXT


def test_generation_scores_read_the_mmdocrag_transcript_as_citations():
    output = mmdocrag.transcript_output(_record())

    scores = {
        s["name"]: s["value"]
        for s in generation_scores(output, mmdocrag.expected_output(_question()))
    }

    assert scores["citation_precision"] == 1.0
    assert scores["citation_recall"] == 1.0
    assert scores["citation_gold_precision"] == 1.0
    assert scores["tool_decision_correct"] is True
    assert "abstention_accuracy" not in scores
    assert scores["false_abstention"] is False


def test_efficiency_scores_give_tokens_searches_and_latency_split():
    scores = mmdocrag.efficiency_scores(mmdocrag.transcript_output(_record()))

    assert scores["tokens_input"] == 250.0
    assert scores["tokens_output"] == 50.0
    assert scores["llm_calls"] == 2.0
    assert scores["search_count"] == 1.0
    assert scores["retrieval_seconds"] == 2.0
    assert scores["generation_seconds"] == pytest.approx(8.0)
    assert scores["end_to_end_seconds"] == 10.0
    assert scores["tokens_tool_result_est"] == pytest.approx(len(RESULT_TEXT) / 4)


def test_unreported_usage_gives_no_token_score_instead_of_zero():
    record = _record(
        usage={"input_tokens": None, "output_tokens": None, "llm_calls": 2, "reported": False}
    )

    scores = mmdocrag.efficiency_scores(mmdocrag.transcript_output(record))

    assert "tokens_input" not in scores
    assert "tokens_output" not in scores
    assert scores["llm_calls"] == 2.0


def test_task_returns_the_output_of_the_item_question_and_refuses_a_missing_record():
    task = mmdocrag.make_task({"mmdoc-0007": _record()})

    output = task(item={"metadata": {"question_id": "mmdoc-0007"}})

    assert output["answer"] == "Alpha is beta [1]."
    with pytest.raises(RuntimeError, match="mmdoc-0009"):
        task(item={"metadata": {"question_id": "mmdoc-0009"}})


def test_failed_record_has_an_empty_answer_and_no_passages():
    output = mmdocrag.transcript_output(_record(status="timeout", answer="", searches=[]))

    assert output["answer"] == ""
    assert output["transcript"]["turns"][0]["tool_calls"] == []


# ----- report ----------------------------------------------------------------------------------


def _item(question_id, qtype, **scores):
    return {
        "question_id": question_id,
        "type": qtype,
        "scores": scores,
        "answer": "x",
        "usage": {"input_tokens": 100, "output_tokens": 10, "llm_calls": 1, "reported": True},
        "search_count": 1,
        "tool_result_chars": 400,
        "retrieval_seconds": 1.0,
        "elapsed_seconds": 5.0,
    }


def test_report_names_the_judge_splits_by_type_and_marks_llm_judged_rows():
    items = [
        _item("a", "table", groundedness_langfuse=1.0, citation_precision=1.0),
        _item("b", "table", groundedness_langfuse=0.0, citation_precision=0.5),
        _item("c", "factual", groundedness_langfuse=1.0),
    ]
    text = mmdocrag.render_report(items, judge_model="deepseek-v4-pro")

    assert "deepseek-v4-pro" in text
    assert "LLM-judged, not human-checked" in text
    assert "Faithfulness (Check Answer Groundedness)" in text
    assert "Citation precision" in text


def test_report_labels_the_three_gallery_rows_with_the_template_and_judge():
    text = mmdocrag.render_report(
        [_item("a", "table", correctness_langfuse=1.0)], judge_model="deepseek-v4-pro"
    )

    row = next(line for line in text.splitlines() if line.startswith("| Correctness"))
    assert (
        "Langfuse gallery template (v4.77.0), run in-process by `deepseek-v4-pro`, LLM-judged"
        in row
    )
    assert "RAGAS AnswerCorrectness" not in row
    assert "NoiseSensitivity" in text  # named only as dropped, in the header


def test_report_token_and_time_summary_has_mean_p50_and_p95():
    items = [{**_item(str(i), "table"), "elapsed_seconds": float(i)} for i in range(1, 21)]
    text = mmdocrag.render_report(items, judge_model="m")

    row = next(line for line in text.splitlines() if line.startswith("| End-to-end seconds"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert float(cells[1]) == pytest.approx(10.5)  # mean of 1..20
    assert float(cells[2]) == pytest.approx(10.5, abs=0.6)  # p50
    assert float(cells[3]) >= 19.0  # p95


def test_report_without_items_says_so():
    assert "no items" in mmdocrag.render_report([], judge_model="m")


def test_numeric_score_maps_categorical_verdicts_and_refuses_unknown():
    assert mmdocrag.numeric_score("true") == 1.0
    assert mmdocrag.numeric_score("False") == 0.0
    assert mmdocrag.numeric_score(True) == 1.0
    assert mmdocrag.numeric_score("unknown") is None
    assert mmdocrag.numeric_score(None) is None


def test_report_names_the_subset_with_its_per_type_counts_and_seed():
    items = [_item("mmdoc-1", "factual"), _item("mmdoc-2", "table"), _item("mmdoc-3", "table")]

    text = mmdocrag.render_report(
        items, judge_model="deepseek-v4-pro", total_questions=72, subset_seed=260
    )

    assert (
        "Subset: 3 of 72 questions, stratified by type (2 table, 0 multi_section, 1 factual" in text
    )
    assert "seed 260" in text
    assert "LLM-judged, not human-checked" in text


def test_comparison_counts_differing_verdicts_on_shared_questions_only():
    flash = [
        _item("mmdoc-1", "table", groundedness_langfuse=1.0, goal_accuracy_ragas=0.5),
        _item("mmdoc-2", "table", groundedness_langfuse=1.0),
        _item("mmdoc-9", "table", groundedness_langfuse=0.0),
    ]
    pro = [
        _item("mmdoc-1", "table", groundedness_langfuse=0.0, goal_accuracy_ragas=0.9),
        _item("mmdoc-2", "table", groundedness_langfuse=1.0),
    ]

    text = mmdocrag.render_comparison(flash, pro, flash_label="flash", pro_label="pro")

    assert "2 questions scored by both judges" in text
    row = next(line for line in text.splitlines() if line.startswith("| Faithfulness"))
    assert "| 2 | 1.000 | 0.500 | -0.500 | 1 of 2 |" in row
    goal = next(line for line in text.splitlines() if line.startswith("| Goal accuracy"))
    assert "| 1 | 0.500 | 0.900 | +0.400 | 1 of 1 |" in goal


# ----- gallery templates (verbatim) ------------------------------------------------------------

# SHA-256 of the gallery text as extracted from Langfuse 4.77.0 (scratchpad gallery-templates.json).
TEMPLATE_DIGESTS = {
    "CHECK_CORRECTNESS_TEMPLATE": (
        "b7f1fc06fb09471fbae5f2b19e51e1d9e4a729564bcdead1aa1202184ff9725f"
    ),
    "CHECK_ANSWER_GROUNDEDNESS_TEMPLATE": (
        "b0ad4cb34eca4c28d5922f4d32755d211d0f9784602abe1a49e62323c77912e3"
    ),
    "CHECK_ANSWER_RELEVANCE_TEMPLATE": (
        "7d171e537215a34625ae5e6175791470068112471203d16f99308adb18cd7cc4"
    ),
}


@pytest.mark.parametrize("name, digest", sorted(TEMPLATE_DIGESTS.items()))
def test_gallery_template_text_is_the_verbatim_langfuse_text(name, digest):
    text = getattr(templates, name)

    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == digest
    assert "{{" in text and "}}" in text


def test_gallery_scores_are_three_named_scores_with_their_label_maps():
    assert gallery.GALLERY_SCORES == (
        "correctness_langfuse",
        "groundedness_langfuse",
        "relevance_langfuse",
    )
    by_name = {spec.score_name: spec for spec in gallery.JUDGES}
    assert by_name["correctness_langfuse"].scores == {"true": 1.0, "false": 0.0}
    assert by_name["groundedness_langfuse"].scores == {
        "Grounded": 1.0,
        "Somewhat grounded": 0.5,
        "Not grounded": 0.0,
    }
    assert by_name["relevance_langfuse"].scores == {
        "Relevant": 1.0,
        "Somewhat relevant": 0.5,
        "Not relevant": 0.0,
    }


def test_server_fields_take_question_answer_and_one_line_per_tool_result():
    output = mmdocrag.transcript_output(_record())

    question, answer, context = gallery.server_fields(
        {"turns": [{"text": "What is alpha?"}]}, output
    )

    assert question == "What is alpha?"
    assert answer == "Alpha is beta [1]."
    assert context == RESULT_TEXT


def test_server_fields_without_tool_results_say_so():
    empty = {"transcript": {"turns": [{"answer": "", "tool_calls": []}]}}

    _, _, context = gallery.server_fields({"turns": [{"text": "q"}]}, empty)

    assert context == gallery.NO_CONTEXT


def test_correctness_prompt_maps_the_answer_and_the_gold_reference():
    spec = gallery.JUDGES[0]
    values = {"question": "q", "answer": "Alpha is beta.", "context": "c", "reference": "Alpha"}

    prompt = gallery.build_prompt(spec, values)

    assert "Actual assistant output: Alpha is beta." in prompt
    assert "Expected output: Alpha" in prompt
    assert "{{" not in prompt
    assert prompt.endswith(gallery.REPLY_CORRECTNESS)


def test_groundedness_and_relevance_prompts_map_question_answer_and_context():
    values = {"question": "Q?", "answer": "A.", "context": "CTX", "reference": ""}
    grounded = gallery.build_prompt(gallery.JUDGES[1], values)
    relevant = gallery.build_prompt(gallery.JUDGES[2], values)

    assert "User input: Q?\nAssistant output: A.\nContext: CTX" in grounded
    assert "User request: Q?\nAssistant output: A." in relevant
    assert "{{" not in grounded and "{{" not in relevant


def test_render_does_not_reread_a_filled_value():
    text = gallery.render(
        "Q: {{question}} A: {{answer}}", {"question": "x {{answer}}", "answer": "a"}
    )

    assert text == "Q: x {{answer}} A: a"


def test_parse_label_is_strict_about_the_first_word_and_whole_words():
    labels = ("Grounded", "Somewhat grounded", "Not grounded")

    assert gallery.parse_label("Somewhat grounded. The claim is partly there.", labels)[0] == (
        "Somewhat grounded"
    )
    assert gallery.parse_label("**Not grounded**: nothing supports it", labels)[0] == "Not grounded"
    assert gallery.parse_label("Groundedness is high", labels)[0] is None
    assert gallery.parse_label("The answer is grounded.", labels)[0] is None
    assert gallery.parse_label("Ungrounded", labels)[0] is None
    assert gallery.parse_label("", labels)[0] is None


def test_correctness_label_is_the_first_word_true_or_false():
    labels = ("true", "false")

    assert gallery.parse_label("true. Same meaning.", labels) == ("true", "Same meaning.")
    assert gallery.parse_label("False, the gold says 27.", labels)[0] == "false"
    assert gallery.parse_label("trueish", labels)[0] is None
    assert gallery.parse_label("I think it is true", labels)[0] is None


# ----- gallery evaluator (injected judge) ------------------------------------------------------


def _judge(replies):
    """A judge that returns the reply for the template it was asked (by a phrase of the prompt)."""
    calls = []

    def judge(system, user, *, model, base_url, api_key):
        calls.append({"system": system, "user": user, "model": model})
        for phrase, reply in replies:
            if phrase in user:
                if isinstance(reply, Exception):
                    raise reply
                return reply
        raise AssertionError("no scripted reply for this prompt")

    judge.calls = calls
    return judge


_PHRASES = (
    ("Expected output:", "correctness"),
    ("User input:", "groundedness"),
    ("User request:", "relevance"),
)


def _evaluator(judge, reasons_path=None):
    return gallery.make_gallery_evaluator(
        model="deepseek-v4-pro",
        base_url="https://gateway.example",
        api_key="k",
        reasons_path=reasons_path,
        judge=judge,
    )


def _eval_kwargs(reference="Alpha"):
    return {
        "input": {"turns": [{"text": "What is alpha?"}]},
        "output": mmdocrag.transcript_output(_record()),
        "expected_output": {"reference": reference, "answerable": True},
    }


def test_gallery_evaluator_scores_each_template_with_its_label_and_passes_the_model():
    judge = _judge(
        [
            ("Expected output:", "true. Same meaning."),
            ("User input:", "Somewhat grounded. Partly supported."),
            ("User request:", "Relevant. It answers the question."),
        ]
    )

    results = _evaluator(judge)(**_eval_kwargs())

    values = {r.name: r.value for r in results}
    assert values == {
        "correctness_langfuse": 1.0,
        "groundedness_langfuse": 0.5,
        "relevance_langfuse": 1.0,
    }
    assert {r.metadata["label"] for r in results} == {"true", "Somewhat grounded", "Relevant"}
    assert all(call["model"] == "deepseek-v4-pro" for call in judge.calls)
    assert all(call["system"] == "" for call in judge.calls)


def test_a_reply_that_does_not_start_with_a_label_gives_no_score_and_is_logged(tmp_path):
    reasons = tmp_path / "reasons.jsonl"
    judge = _judge(
        [
            ("Expected output:", "I believe it is correct"),
            ("User input:", "Grounded"),
            ("User request:", "Relevant"),
        ]
    )

    results = _evaluator(judge, reasons)(**_eval_kwargs())

    names = {r.name for r in results}
    assert "correctness_langfuse" not in names
    assert {"groundedness_langfuse", "relevance_langfuse"} <= names
    logged = [json.loads(line) for line in reasons.read_text(encoding="utf-8").splitlines()]
    correctness = next(row for row in logged if row["judge"] == "correctness_langfuse")
    assert correctness["verdict"] is None
    assert "does not start with a label" in correctness["reason"]


def test_a_failing_call_gives_no_score_and_never_a_pass():
    judge = _judge(
        [
            ("Expected output:", RuntimeError("gateway down")),
            ("User input:", "Grounded"),
            ("User request:", "Not relevant"),
        ]
    )

    results = _evaluator(judge)(**_eval_kwargs())

    values = {r.name: r.value for r in results}
    assert "correctness_langfuse" not in values
    assert values["relevance_langfuse"] == 0.0


def test_correctness_is_skipped_without_a_gold_answer_and_the_others_still_run():
    judge = _judge([("User input:", "Grounded"), ("User request:", "Relevant")])

    results = _evaluator(judge)(**_eval_kwargs(reference=""))

    assert {r.name for r in results} == {"groundedness_langfuse", "relevance_langfuse"}
    assert not any("Expected output:" in call["user"] for call in judge.calls)


def test_the_gallery_evaluator_needs_a_model():
    with pytest.raises(RuntimeError, match="JUDGE_INPROC_MODEL"):
        gallery.make_gallery_evaluator(model="", base_url="u", api_key="k", judge=_judge([]))


def test_llm_settings_come_from_the_environment_and_refuse_when_unset():
    assert gallery.llm_settings_from_env({"LLM_BASE_URL": " https://g ", "LLM_API_KEY": "k"}) == (
        "https://g",
        "k",
    )
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        gallery.llm_settings_from_env({"LLM_BASE_URL": "", "LLM_API_KEY": "k"})


# ----- RAGAS goal accuracy (optional) ----------------------------------------------------------


class _Result:
    def __init__(self, value, reason="ok"):
        self.value = value
        self.reason = reason


class _Fake:
    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error
        self.calls = []

    def score(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return _Result(self.value)


def test_goal_evaluator_scores_goal_accuracy_only():
    goal = _Fake(1.0)
    evaluate = ragas_mod.make_ragas_item_evaluator(goal=goal)

    results = evaluate(**_eval_kwargs())

    assert {r.name: r.value for r in results} == {"goal_accuracy_ragas": 1.0}
    assert len(goal.calls) == 1


def test_goal_accuracy_is_not_scored_by_default_and_noise_and_correctness_are_gone():
    assert not hasattr(ragas_mod, "NOISE_SCORE")
    assert not hasattr(ragas_mod, "CORRECTNESS_SCORE")
    names = {row[1] for row in mmdocrag.RUN_ROWS}
    assert "noise_sensitivity_ragas" not in names
    assert "correctness_ragas_fallback" not in names
    assert "Check Answer Groundedness" not in names


def test_a_failing_goal_judge_gives_no_score_and_is_logged(tmp_path):
    reasons = tmp_path / "reasons.jsonl"
    evaluate = ragas_mod.make_ragas_item_evaluator(
        goal=_Fake(error=RuntimeError("gateway down")), reasons_path=reasons
    )

    results = evaluate(**_eval_kwargs())

    assert results == []
    assert "gateway down" in reasons.read_text(encoding="utf-8")


# ----- the run against fakes -------------------------------------------------------------------


class _FakeDataset:
    def __init__(self, items, *, fail=False):
        self.id = "ds-1"
        self.items = items
        self.fail = fail
        self.experiments = []

    def run_experiment(
        self, *, name, run_name, description, task, evaluators, max_concurrency, metadata
    ):
        if self.fail:
            raise RuntimeError("experiment crashed")
        results = []
        for item in self.items:
            output = task(item=item)
            evaluations = []
            for evaluator in evaluators:
                evaluations.extend(
                    evaluator(
                        input=item.input,
                        output=output,
                        expected_output=item.expected_output,
                        metadata=item.metadata,
                    )
                )
            results.append(
                SimpleNamespace(item=item, output=output, evaluations=evaluations, trace_id="t-7")
            )
        self.experiments.append(name)
        return SimpleNamespace(item_results=results)


class _FakeLangfuse:
    def __init__(self, dataset):
        self._dataset = dataset
        self.flushed = 0

    def get_dataset(self, name):
        return self._dataset

    def flush(self):
        self.flushed += 1


def _dataset_item(question_id):
    return SimpleNamespace(
        id=f"rag-generation-{question_id}",
        input={"turns": [{"text": "What is alpha?"}]},
        expected_output={
            "expected_source": "document",
            "answerable": True,
            "gold_documents": ["report-a.pdf"],
            "reference": "Alpha",
        },
        metadata={"question_id": question_id, "type": "table"},
    )


def _gallery_stub(**_):
    """A gallery evaluator stand-in: three fixed gallery scores with their labels."""

    def evaluate(**_kwargs):
        return [
            SimpleNamespace(name="correctness_langfuse", value=1.0, metadata={"label": "true"}),
            SimpleNamespace(
                name="groundedness_langfuse", value=0.5, metadata={"label": "Somewhat grounded"}
            ),
            SimpleNamespace(name="relevance_langfuse", value=1.0, metadata={"label": "Relevant"}),
        ]

    return evaluate


def test_run_writes_one_row_per_question_with_the_gallery_scores_and_labels(tmp_path):
    from langfuse_eval.rag_generation import mmdocrag_run

    dataset = _FakeDataset([_dataset_item("mmdoc-0007")])
    out = tmp_path / "items.jsonl"

    summary = mmdocrag_run.run_generation(
        client=_FakeLangfuse(dataset),
        questions=[_question()],
        records={"mmdoc-0007": _record()},
        run_name="mmdocrag-generation__t",
        reasons_path=tmp_path / "reasons.jsonl",
        out_path=out,
        judge_model="deepseek-v4-pro",
        gallery_evaluator=_gallery_stub(),
    )

    (row,) = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert row["question_id"] == "mmdoc-0007"
    assert row["scores"]["correctness_langfuse"] == 1.0
    assert row["scores"]["groundedness_langfuse"] == 0.5
    assert row["scores"]["relevance_langfuse"] == 1.0
    assert row["labels"]["groundedness_langfuse"] == "Somewhat grounded"
    assert row["scores"]["citation_precision"] == 1.0
    assert "goal_accuracy_ragas" not in row["scores"]
    assert row["usage"]["input_tokens"] == 250
    assert summary["gallery_scores_missing_items"] == 0
    assert summary["goal_accuracy"] is False
    assert dataset.experiments == ["mmdocrag-generation__t"]


def test_run_makes_no_server_rule_and_no_http_call(tmp_path):
    from langfuse_eval.rag_generation import mmdocrag_run

    assert not hasattr(mmdocrag_run, "LangfuseHttp")
    assert not hasattr(mmdocrag_run, "create_rule")
    assert not hasattr(mmdocrag_run, "wait_for_server_scores")
    assert not hasattr(mmdocrag, "rule_payload")

    out = tmp_path / "items.jsonl"
    mmdocrag_run.run_generation(
        client=_FakeLangfuse(_FakeDataset([_dataset_item("mmdoc-0007")])),
        questions=[_question()],
        records={"mmdoc-0007": _record()},
        run_name="r",
        reasons_path=tmp_path / "r.jsonl",
        out_path=out,
        judge_model="deepseek-v4-pro",
        gallery_evaluator=_gallery_stub(),
    )

    assert out.exists()


def test_run_still_fails_cleanly_when_the_experiment_fails(tmp_path):
    from langfuse_eval.rag_generation import mmdocrag_run

    client = _FakeLangfuse(_FakeDataset([_dataset_item("mmdoc-0007")], fail=True))

    with pytest.raises(RuntimeError, match="experiment crashed"):
        mmdocrag_run.run_generation(
            client=client,
            questions=[_question()],
            records={"mmdoc-0007": _record()},
            run_name="r",
            reasons_path=tmp_path / "r.jsonl",
            out_path=tmp_path / "items.jsonl",
            judge_model="deepseek-v4-pro",
            gallery_evaluator=_gallery_stub(),
        )
    assert not (tmp_path / "items.jsonl").exists()


def test_run_refuses_to_start_when_a_question_has_no_recorded_turn(tmp_path):
    from langfuse_eval.rag_generation import mmdocrag_run

    with pytest.raises(RuntimeError, match="no recorded agent turn"):
        mmdocrag_run.run_generation(
            client=_FakeLangfuse(_FakeDataset([_dataset_item("mmdoc-0007")])),
            questions=[_question()],
            records={},
            run_name="r",
            reasons_path=tmp_path / "r.jsonl",
            out_path=tmp_path / "i.jsonl",
            judge_model="deepseek-v4-pro",
            gallery_evaluator=_gallery_stub(),
        )
    assert not (tmp_path / "i.jsonl").exists()


def test_cli_run_refuses_to_start_without_the_judge_model(monkeypatch, tmp_path):
    from langfuse_eval import cli

    monkeypatch.delenv("JUDGE_INPROC_MODEL", raising=False)
    args = cli.build_parser().parse_args(
        ["mmdocrag-generation", "run", "--agent-log", str(tmp_path / "log.jsonl")]
    )

    assert args.handler(args) == 1


def test_cli_exposes_the_three_mmdocrag_generation_commands():
    from langfuse_eval import cli

    parser = cli.build_parser()
    for command in ("sync", "run", "report"):
        args = parser.parse_args(
            ["mmdocrag-generation", command]
            + (["--agent-log", "x.jsonl"] if command == "run" else [])
        )
        assert args.mmdocrag_generation_command == command


def _subset_questions():
    types = ["factual"] * 2 + ["table"] * 10 + ["multi_section"] * 5
    return [_question(id=f"mmdoc-{index:04d}", type=qtype) for index, qtype in enumerate(types)]


def test_stratified_ids_take_all_of_a_small_type_and_are_seeded():
    questions = _subset_questions()

    first = mmdocrag.stratified_ids(questions, 3, seed=260)

    assert first == mmdocrag.stratified_ids(questions, 3, seed=260)
    by_type = {q.id: q.type for q in questions}
    picked = [by_type[qid] for qid in first]
    assert picked.count("factual") == 2
    assert picked.count("table") == 3
    assert picked.count("multi_section") == 3
    assert first == sorted(first)


def test_run_scores_in_batches_and_resumes_after_the_finished_question(tmp_path):
    from langfuse_eval.rag_generation import mmdocrag_run

    dataset = _FakeDataset([_dataset_item("mmdoc-0007"), _dataset_item("mmdoc-0008")])
    out = tmp_path / "items.jsonl"
    out.write_text(json.dumps({"question_id": "mmdoc-0007", "scores": {}}) + "\n", encoding="utf-8")

    summary = mmdocrag_run.run_generation(
        client=_FakeLangfuse(dataset),
        questions=[_question(id="mmdoc-0007"), _question(id="mmdoc-0008")],
        records={"mmdoc-0007": _record(), "mmdoc-0008": _record()},
        run_name="mmdocrag-generation__t",
        reasons_path=tmp_path / "r.jsonl",
        out_path=out,
        judge_model="deepseek-v4-pro",
        gallery_evaluator=_gallery_stub(),
        batch_size=1,
    )

    assert dataset.experiments == ["mmdocrag-generation__t"]
    assert summary["scored_this_invocation"] == 1
    assert summary["skipped_already_done"] == 1
    assert summary["items"] == 2
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["question_id"] for line in lines] == ["mmdoc-0007", "mmdoc-0008"]


def test_run_with_batch_size_one_is_one_experiment_and_one_append_per_question(tmp_path):
    from langfuse_eval.rag_generation import mmdocrag_run

    dataset = _FakeDataset([_dataset_item("mmdoc-0007"), _dataset_item("mmdoc-0008")])
    out = tmp_path / "items.jsonl"

    summary = mmdocrag_run.run_generation(
        client=_FakeLangfuse(dataset),
        questions=[_question(id="mmdoc-0007"), _question(id="mmdoc-0008")],
        records={"mmdoc-0007": _record(), "mmdoc-0008": _record()},
        run_name="mmdocrag-generation__t",
        reasons_path=tmp_path / "r.jsonl",
        out_path=out,
        judge_model="deepseek-v4-pro",
        gallery_evaluator=_gallery_stub(),
        batch_size=1,
    )

    assert len(dataset.experiments) == 2
    assert summary["scored_this_invocation"] == 2
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2


def test_cli_run_accepts_the_subset_batch_and_goal_options(tmp_path):
    from langfuse_eval import cli

    log = str(tmp_path / "log.jsonl")
    args = cli.build_parser().parse_args(
        [
            "mmdocrag-generation",
            "run",
            "--agent-log",
            log,
            "--per-type",
            "8",
            "--seed",
            "260",
            "--batch-size",
            "2",
            "--goal-accuracy",
        ]
    )

    assert (args.per_type, args.seed, args.batch_size) == (8, 260, 2)
    assert args.goal_accuracy is True
    default = cli.build_parser().parse_args(["mmdocrag-generation", "run", "--agent-log", log])
    assert (default.per_type, default.seed, default.batch_size) == (None, 260, 1)
    assert default.goal_accuracy is False


def test_cli_report_has_no_template_flag_and_keeps_the_compare_options(tmp_path):
    from langfuse_eval import cli

    report = cli.build_parser().parse_args(
        ["mmdocrag-generation", "report", "--compare-items", str(tmp_path / "flash.jsonl")]
    )

    assert not hasattr(report, "template_judges")
    assert report.compare_items == tmp_path / "flash.jsonl"
    assert report.compare_label == "deepseek-v4.1-flash"
