"""MMDocRAG generation scoring (issue #260, phase B): dataset items, transcripts, scores, report.

No network and no agent: the agent records are hand-written in the driver's shape, the judges are
fakes with the RAGAS result interface, and the Langfuse client is a recording fake.
"""

import json
from types import SimpleNamespace

import pytest

from langfuse_eval.rag_generation import mmdocrag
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


# ----- RAGAS evaluators (fake judges) ----------------------------------------------------------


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


def test_ragas_evaluator_scores_correctness_goal_and_noise_with_the_gold_answer():
    correctness, goal, noise = _Fake(0.5), _Fake(1.0), _Fake(0.25)
    evaluate = ragas_mod.make_ragas_item_evaluator(correctness=correctness, goal=goal, noise=noise)

    results = evaluate(
        input={"turns": [{"text": "What is alpha?"}]},
        output=mmdocrag.transcript_output(_record()),
        expected_output={"reference": "Alpha", "answerable": True},
        metadata={},
    )

    values = {r.name: r.value for r in results}
    assert values == {
        "correctness_ragas_fallback": 0.5,
        "goal_accuracy_ragas": 1.0,
        "noise_sensitivity_ragas": 0.25,
    }
    assert correctness.calls[0]["reference"] == "Alpha"
    assert noise.calls[0]["retrieved_contexts"][0].startswith("[1] report-a.pdf")


def test_a_failing_judge_gives_no_score_and_is_logged_not_scored(tmp_path):
    reasons = tmp_path / "reasons.jsonl"
    evaluate = ragas_mod.make_ragas_item_evaluator(
        correctness=_Fake(error=RuntimeError("gateway down")),
        goal=_Fake(1.0),
        noise=_Fake(0.0),
        reasons_path=reasons,
    )

    results = evaluate(
        input={"turns": [{"text": "q"}]},
        output=mmdocrag.transcript_output(_record()),
        expected_output={"reference": "Alpha"},
        metadata={},
    )

    assert "correctness_ragas_fallback" not in {r.name for r in results}
    assert "gateway down" in reasons.read_text(encoding="utf-8")


def test_noise_sensitivity_is_not_run_without_passages():
    noise = _Fake(0.0)
    evaluate = ragas_mod.make_ragas_item_evaluator(
        correctness=_Fake(1.0), goal=_Fake(1.0), noise=noise
    )

    evaluate(
        input={"turns": [{"text": "q"}]},
        output=mmdocrag.transcript_output(_record(searches=[], answer="I cannot say.")),
        expected_output={"reference": "Alpha"},
        metadata={},
    )

    assert noise.calls == []


# ----- server-side rule and report -------------------------------------------------------------


def test_rule_payload_is_root_observations_of_the_one_dataset_with_both_evaluators():
    payload = mmdocrag.rule_payload("ds-1", ["ev-a", "ev-b"], name="temp")

    assert payload["enabled"] is True
    assert payload["sampling"] == 1
    assert payload["filter"] == [
        {"type": "boolean", "column": "isRootObservation", "operator": "=", "value": True},
        {"type": "stringOptions", "column": "datasetId", "operator": "any of", "value": ["ds-1"]},
    ]
    assert payload["evaluatorAssignments"] == [{"evaluatorId": "ev-a"}, {"evaluatorId": "ev-b"}]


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
        _item("a", "table", **{"Check Answer Groundedness": 1.0, "citation_precision": 1.0}),
        _item("b", "table", **{"Check Answer Groundedness": 0.0, "citation_precision": 0.5}),
        _item("c", "factual", **{"Check Answer Groundedness": 1.0}),
    ]
    text = mmdocrag.render_report(items, judge_model="deepseek-v4.1-flash")

    assert "deepseek-v4.1-flash" in text
    assert "LLM-judged, not human-checked" in text
    assert "Faithfulness (Langfuse Check Answer Groundedness)" in text
    assert "Citation precision" in text
    assert "| table |" in text.lower() or "table" in text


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


# ----- the run against fakes -------------------------------------------------------------------


class _FakeHttp:
    def __init__(self):
        self.calls = []

    def get(self, path):
        return {
            "data": [
                {"id": "ev-ground", "name": "Check Answer Groundedness"},
                {"id": "ev-rel", "name": "Answer Relevance"},
                {"id": "ev-other", "name": "Something else"},
            ]
        }

    def post(self, path, body):
        self.calls.append(("POST", path, body))
        return {"id": "rule-1"}

    def patch(self, path, body):
        self.calls.append(("PATCH", path, body))
        return {}


class _FakeRagas:
    """Stands in for the in-process RAGAS item evaluator (no judge model)."""

    def __call__(self, *, input, output, expected_output, **_):
        return [SimpleNamespace(name="goal_accuracy_ragas", value=1.0)]


class _Score:
    def __init__(self, name, value, updated_at=1):
        self.name = name
        self.value = value
        self.updated_at = updated_at


class _FakeApi:
    def __init__(self, scores):
        self.scores = self
        self._scores = scores

    def get_many(self, *, trace_id, limit, cursor):
        from types import SimpleNamespace

        return SimpleNamespace(
            data=self._scores.get(trace_id, []), meta=SimpleNamespace(cursor=None)
        )


class _FakeDataset:
    def __init__(self, items, *, fail=False):
        self.id = "ds-1"
        self.items = items
        self.fail = fail
        self.experiments = []
        self.extra = []  # extra evaluations every item returns (template judges in these tests)

    def run_experiment(self, *, name, task, evaluators, run_evaluators=(), **kwargs):
        from types import SimpleNamespace

        if self.fail:
            raise RuntimeError("experiment crashed")
        results = []
        for item in self.items:
            output = task(item=item)
            evaluations = [
                SimpleNamespace(name="citation_precision", value=1.0),
                SimpleNamespace(name="tool_decision_correct", value=True),
                *self.extra,
            ]
            results.append(
                SimpleNamespace(
                    item=item,
                    output=output,
                    evaluations=evaluations,
                    trace_id="trace-7",
                )
            )
        self.experiments.append(name)
        return SimpleNamespace(item_results=results)


class _FakeLangfuse:
    def __init__(self, dataset, scores):
        self._dataset = dataset
        self.api = _FakeApi(scores)

    def get_dataset(self, name):
        return self._dataset

    def flush(self):
        pass


def _dataset_item(question_id):
    return SimpleNamespace(
        id=f"rag-generation-{question_id}",
        metadata={"question_id": question_id, "type": "table"},
    )


def test_run_disables_the_rule_again_and_writes_local_and_server_scores(tmp_path):
    dataset = _FakeDataset([_dataset_item("mmdoc-0007")])
    ragas = _FakeRagas()
    server = [
        _Score("Check Answer Groundedness", "true"),
        _Score("Answer Relevance", "unknown"),
    ]
    client = _FakeLangfuse(dataset, {"trace-7": server})
    http = _FakeHttp()
    records = {"mmdoc-0007": _record()}
    out = tmp_path / "items.jsonl"

    from langfuse_eval.rag_generation import mmdocrag_run

    summary = mmdocrag_run.run_generation(
        client=client,
        http=http,
        questions=[_question()],
        records=records,
        run_name="mmdocrag-generation__t",
        reasons_path=tmp_path / "reasons.jsonl",
        out_path=out,
        judge_model="deepseek-v4.1-flash",
        wait_timeout_s=0,
        ragas_evaluator=ragas,
    )

    assert summary["rule_disabled"] is True
    assert http.calls[0][0] == "POST"
    assert http.calls[0][2]["filter"][1]["value"] == ["ds-1"]
    assert http.calls[-1] == ("PATCH", "/api/public/v2/evaluation-rules/rule-1", {"enabled": False})
    (row,) = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert row["question_id"] == "mmdoc-0007"
    assert row["scores"]["Check Answer Groundedness"] == 1.0
    assert "Answer Relevance" not in row["scores"]
    assert row["scores"]["citation_precision"] == 1.0
    assert row["usage"]["input_tokens"] == 250


def test_run_still_disables_the_rule_when_the_experiment_fails(tmp_path):
    client = _FakeLangfuse(_FakeDataset([_dataset_item("mmdoc-0007")], fail=True), {})
    http = _FakeHttp()

    from langfuse_eval.rag_generation import mmdocrag_run

    with pytest.raises(RuntimeError, match="experiment crashed"):
        mmdocrag_run.run_generation(
            client=client,
            http=http,
            questions=[_question()],
            records={"mmdoc-0007": _record()},
            run_name="mmdocrag-generation__t",
            reasons_path=tmp_path / "r.jsonl",
            out_path=tmp_path / "items.jsonl",
            judge_model="deepseek-v4.1-flash",
            wait_timeout_s=0,
            ragas_evaluator=_FakeRagas(),
        )

    assert http.calls[-1] == ("PATCH", "/api/public/v2/evaluation-rules/rule-1", {"enabled": False})


def test_run_refuses_to_start_when_a_question_has_no_recorded_turn(tmp_path):
    from langfuse_eval.rag_generation import mmdocrag_run

    http = _FakeHttp()
    with pytest.raises(RuntimeError, match="no recorded agent turn"):
        mmdocrag_run.run_generation(
            client=_FakeLangfuse(_FakeDataset([_dataset_item("mmdoc-0007")]), {}),
            http=http,
            questions=[_question()],
            records={},
            run_name="r",
            reasons_path=tmp_path / "r.jsonl",
            out_path=tmp_path / "i.jsonl",
            judge_model="deepseek-v4.1-flash",
        )
    assert http.calls == []


def test_missing_evaluator_is_an_error_not_a_silent_skip():
    from langfuse_eval.rag_generation import mmdocrag_run

    class OnlyOne(_FakeHttp):
        def get(self, path):
            return {"data": [{"id": "ev-ground", "name": "Check Answer Groundedness"}]}

    with pytest.raises(RuntimeError, match="Answer Relevance"):
        mmdocrag_run.find_evaluator_ids(OnlyOne())


class _ScriptedApi:
    """A scores endpoint that returns the next scripted list on each call (the last one repeats)."""

    def __init__(self, script):
        self._script = list(script)
        self.calls = 0
        self.scores = self

    def get_many(self, *, trace_id, limit, cursor):
        self.calls += 1
        data = self._script.pop(0) if len(self._script) > 1 else self._script[0]
        return SimpleNamespace(data=data, meta=SimpleNamespace(cursor=None))


def test_wait_polls_until_both_server_scores_exist_or_the_timeout_passes():
    from langfuse_eval.rag_generation import mmdocrag_run

    api = _ScriptedApi(
        [
            [_Score("Check Answer Groundedness", "true")],
            [_Score("Check Answer Groundedness", "true"), _Score("Answer Relevance", "false")],
        ]
    )
    client = SimpleNamespace(api=api)

    found = mmdocrag_run.wait_for_server_scores(
        client,
        ["trace-7"],
        poll_s=0,
        timeout_s=1000,
        now=lambda: 0.0,
        sleep=lambda s: None,
    )

    assert found["trace-7"] == {"Check Answer Groundedness": 1.0, "Answer Relevance": 0.0}
    assert api.calls == 2


def test_an_unknown_verdict_counts_as_run_so_the_wait_ends_at_once():
    from langfuse_eval.rag_generation import mmdocrag_run

    api = _ScriptedApi(
        [[_Score("Check Answer Groundedness", "true"), _Score("Answer Relevance", "unknown")]]
    )

    found = mmdocrag_run.wait_for_server_scores(
        SimpleNamespace(api=api),
        ["trace-7"],
        poll_s=0,
        timeout_s=1000,
        now=lambda: 0.0,
        sleep=lambda s: None,
    )

    assert found["trace-7"] == {"Check Answer Groundedness": 1.0, "Answer Relevance": None}
    assert api.calls == 1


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
    dataset = _FakeDataset([_dataset_item("mmdoc-0007"), _dataset_item("mmdoc-0008")])
    http = _FakeHttp()
    client = _FakeLangfuse(dataset, {"trace-7": []})
    out = tmp_path / "items.jsonl"
    done = {"question_id": "mmdoc-0007", "verdicts": {}, "scores": {}}
    out.write_text(json.dumps(done) + "\n", encoding="utf-8")

    from langfuse_eval.rag_generation import mmdocrag_run

    summary = mmdocrag_run.run_generation(
        client=client,
        http=http,
        questions=[_question(id="mmdoc-0007"), _question(id="mmdoc-0008")],
        records={"mmdoc-0007": _record(), "mmdoc-0008": _record()},
        run_name="mmdocrag-generation__t",
        reasons_path=tmp_path / "r.jsonl",
        out_path=out,
        judge_model="deepseek-v4.1-flash",
        wait_timeout_s=0,
        ragas_evaluator=_FakeRagas(),
        batch_size=1,
    )

    assert dataset.experiments == ["mmdocrag-generation__t"]
    assert [call[0] for call in http.calls] == ["POST", "PATCH"]
    assert summary["scored_this_invocation"] == 1
    assert summary["skipped_already_done"] == 1
    assert summary["items"] == 2
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["question_id"] for line in lines] == ["mmdoc-0007", "mmdoc-0008"]


def test_run_with_batch_size_one_creates_and_disables_one_rule_per_question(tmp_path):
    dataset = _FakeDataset([_dataset_item("mmdoc-0007"), _dataset_item("mmdoc-0008")])
    http = _FakeHttp()

    from langfuse_eval.rag_generation import mmdocrag_run

    summary = mmdocrag_run.run_generation(
        client=_FakeLangfuse(dataset, {"trace-7": []}),
        http=http,
        questions=[_question(id="mmdoc-0007"), _question(id="mmdoc-0008")],
        records={"mmdoc-0007": _record(), "mmdoc-0008": _record()},
        run_name="mmdocrag-generation__t",
        reasons_path=tmp_path / "r.jsonl",
        out_path=tmp_path / "items.jsonl",
        judge_model="deepseek-v4.1-flash",
        wait_timeout_s=0,
        ragas_evaluator=_FakeRagas(),
        batch_size=1,
    )

    assert [call[0] for call in http.calls] == ["POST", "PATCH", "POST", "PATCH"]
    assert all(call[2] == {"enabled": False} for call in http.calls if call[0] == "PATCH")
    assert summary["rule_ids"] == ["rule-1", "rule-1"]
    assert summary["scored_this_invocation"] == 2


def test_cli_run_accepts_the_subset_and_batch_options(tmp_path):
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
        ]
    )

    assert (args.per_type, args.seed, args.batch_size) == (8, 260, 2)
    default = cli.build_parser().parse_args(["mmdocrag-generation", "run", "--agent-log", log])
    assert (default.per_type, default.seed, default.batch_size) == (None, 260, 1)


def test_report_names_the_subset_with_its_per_type_counts_and_seed():
    items = [_item("mmdoc-1", "factual"), _item("mmdoc-2", "table"), _item("mmdoc-3", "table")]

    text = mmdocrag.render_report(
        items, judge_model="deepseek-v4.1-flash", total_questions=72, subset_seed=260
    )

    assert (
        "Subset: 3 of 72 questions, stratified by type (2 table, 0 multi_section, 1 factual" in text
    )
    assert "seed 260" in text
    assert "LLM-judged, not human-checked" in text


def test_fetch_templates_reads_the_two_server_prompts_and_refuses_a_missing_one():
    from langfuse_eval.rag_generation import mmdocrag_judges

    class _Http:
        def __init__(self, names):
            self.names = names

        def get(self, path):
            assert path == "/api/public/v2/evaluators"
            return {
                "data": [
                    {
                        "name": name,
                        "prompt": [{"role": "user", "content": f"T {name} {{{{answer}}}}"}],
                    }
                    for name in self.names
                ]
            }

    templates = mmdocrag_judges.fetch_templates(
        _Http(["Check Answer Groundedness", "Answer Relevance", "Something else"])
    )
    assert set(templates) == {"Check Answer Groundedness", "Answer Relevance"}
    assert templates["Answer Relevance"].startswith("T Answer Relevance")
    with pytest.raises(RuntimeError, match="template not found"):
        mmdocrag_judges.fetch_templates(_Http(["Answer Relevance"]))


def test_render_fills_the_three_variables_once_and_does_not_reread_values():
    from langfuse_eval.rag_generation.mmdocrag_judges import render

    text = render(
        "Q: {{question}} C: {{context}} A: {{answer}}",
        question="x {{answer}}",
        context="ctx",
        answer="ans",
    )
    assert text == "Q: x {{answer}} C: ctx A: ans"


def test_server_fields_follow_the_server_mapping_with_one_line_per_tool_result():
    from langfuse_eval.rag_generation.mmdocrag_judges import NO_CONTEXT, server_fields

    output = mmdocrag.transcript_output(_record())
    question, answer, context = server_fields({"turns": [{"text": "What is alpha?"}]}, output)

    assert question == "What is alpha?"
    assert answer == output["transcript"]["turns"][0]["answer"]
    assert RESULT_TEXT in context
    empty = {"transcript": {"turns": [{"answer": "", "tool_calls": []}]}}
    assert server_fields({"turns": [{"text": "q"}]}, empty)[2] == NO_CONTEXT


def test_template_evaluator_scores_each_template_and_an_error_is_no_verdict():
    from langfuse_eval.rag_generation.mmdocrag_judges import make_template_evaluator

    seen = []

    def fake_judge(system, user, *, model, base_url, api_key):
        seen.append((system, user, model))
        if "Answer relevance" in user:
            raise RuntimeError("gateway down")
        return "true. The claim is in the tool result."

    evaluator = make_template_evaluator(
        {
            "Check Answer Groundedness": "G {{answer}}",
            "Answer Relevance": "Answer relevance {{answer}}",
        },
        model="deepseek-v4-pro",
        base_url="https://gateway.example",
        api_key="k",
        judge=fake_judge,
    )
    results = evaluator(
        input={"turns": [{"text": "q"}]},
        output=mmdocrag.transcript_output(_record()),
        expected_output=None,
    )

    by_name = {r.name: r.value for r in results}
    assert by_name == {"Check Answer Groundedness": "true", "Answer Relevance": "error"}
    assert [model for _, _, model in seen] == ["deepseek-v4-pro", "deepseek-v4-pro"]
    assert all(system == "" for system, _, _ in seen)


def test_template_run_makes_no_rule_and_counts_only_verdict_words_as_present(tmp_path):
    dataset = _FakeDataset([_dataset_item("mmdoc-0007"), _dataset_item("mmdoc-0008")])
    dataset.extra = [
        SimpleNamespace(name="Check Answer Groundedness", value="true"),
        SimpleNamespace(name="Answer Relevance", value="error"),
    ]
    http = _FakeHttp()
    out = tmp_path / "items.jsonl"

    from langfuse_eval.rag_generation import mmdocrag_run

    summary = mmdocrag_run.run_generation(
        client=_FakeLangfuse(dataset, {}),
        http=http,
        questions=[_question(id="mmdoc-0007"), _question(id="mmdoc-0008")],
        records={"mmdoc-0007": _record(), "mmdoc-0008": _record()},
        run_name="mmdocrag-generation__full72__v4-pro",
        reasons_path=tmp_path / "r.jsonl",
        out_path=out,
        judge_model="deepseek-v4-pro",
        ragas_evaluator=_FakeRagas(),
        template_judges=True,
        template_evaluator=lambda **_: [],
    )

    assert http.calls == []
    assert summary["judges"] == "template-in-process"
    assert summary["rule_ids"] == []
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row["verdicts"] == {"Check Answer Groundedness": 1.0}
        assert row["scores"]["Check Answer Groundedness"] == 1.0
    assert summary["server_scores_missing_items"] == 2


def test_template_rows_are_labelled_as_in_process_template_judges():
    items = [_item("mmdoc-1", "table", **{"Check Answer Groundedness": 1.0})]

    text = mmdocrag.render_report(
        items, judge_model="deepseek-v4-pro", total_questions=1, template_judges=True
    )

    assert "run in-process" in text
    assert "`deepseek-v4-pro` (in-process, template text)" in text
    assert "server evaluators are bound to `deepseek-v4.1-flash`" in text


def test_comparison_counts_differing_verdicts_on_shared_questions_only():
    flash = [
        _item("mmdoc-1", "table", **{"Check Answer Groundedness": 1.0, "goal_accuracy_ragas": 0.5}),
        _item("mmdoc-2", "table", **{"Check Answer Groundedness": 1.0}),
        _item("mmdoc-9", "table", **{"Check Answer Groundedness": 0.0}),
    ]
    pro = [
        _item("mmdoc-1", "table", **{"Check Answer Groundedness": 0.0, "goal_accuracy_ragas": 0.9}),
        _item("mmdoc-2", "table", **{"Check Answer Groundedness": 1.0}),
    ]

    text = mmdocrag.render_comparison(flash, pro, flash_label="flash", pro_label="pro")

    assert "2 questions scored by both judges" in text
    row = next(line for line in text.splitlines() if line.startswith("| Faithfulness"))
    assert "| 2 | 1.000 | 0.500 | -0.500 | 1 of 2 |" in row
    goal = next(line for line in text.splitlines() if line.startswith("| Goal accuracy"))
    assert "| 1 | 0.500 | 0.900 | +0.400 | 1 of 1 |" in goal


def test_cli_run_and_report_expose_the_template_and_compare_options(tmp_path):
    from langfuse_eval import cli

    parser = cli.build_parser()
    run = parser.parse_args(
        [
            "mmdocrag-generation",
            "run",
            "--agent-log",
            str(tmp_path / "l.jsonl"),
            "--template-judges",
        ]
    )
    assert run.template_judges is True
    report = parser.parse_args(
        [
            "mmdocrag-generation",
            "report",
            "--template-judges",
            "--compare-items",
            str(tmp_path / "flash.jsonl"),
        ]
    )
    assert report.template_judges is True
    assert report.compare_items == tmp_path / "flash.jsonl"
    assert report.compare_label == "deepseek-v4.1-flash"
