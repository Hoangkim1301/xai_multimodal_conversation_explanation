"""The agent driver's per-question record: searches from the capture and the tool results.

The graph is replaced by a fake invoke that writes the same capture the real retrieval hook
writes, so no agent, store or LLM is needed.
"""

import time

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from langfuse_eval.rag_retrieval import agent_driver  # noqa: E402

CHUNK_1 = {"chunk_id": 1, "source": "a.md", "section": "", "page_start": 1, "page_end": 1}
CHUNK_2 = {"chunk_id": 2, "source": "a.md", "section": "2 X", "page_start": 2, "page_end": 2}
QUESTION = {"question_id": "q1", "type": "factual", "question": "What is X?"}


def _search_turn(query: str, passages: list[dict], final: str) -> list:
    call_id = f"call-{query}"
    return [
        AIMessage(
            content="",
            tool_calls=[{"name": "search_documents", "args": {"query": query}, "id": call_id}],
        ),
        ToolMessage(
            content="[1] a.md ...",
            tool_call_id=call_id,
            name="search_documents",
            artifact={"query": query, "mode": "hybrid", "passages": passages},
        ),
        AIMessage(content=final),
    ]


def _invoke_with(messages: list, captured_chunks: list[dict]):
    def invoke(question: str, question_id: str) -> list:
        sink = agent_driver._CAPTURE.get()
        for chunks in captured_chunks:
            sink.append({"query": "What is X?", "mode": "hybrid", "chunks": chunks})
        return messages

    return invoke


def test_an_answered_turn_records_the_ranked_chunks_and_how_many_the_model_saw():
    messages = _search_turn(
        "What is X?", [{"number": 1, "source": "a.md", "chunk_id": 1}], final="X is Y [1]."
    )
    record = agent_driver.run_question(
        _invoke_with(messages, [[CHUNK_1, CHUNK_2]]), QUESTION, timeout_s=5
    )

    assert record["status"] == "ok"
    assert record["error"] is None
    assert record["tool_calls"] == {"search_documents": 1}
    assert record["answer_head"] == "X is Y [1]."
    (search,) = record["searches"]
    assert [c["chunk_id"] for c in search["chunks"]] == [1, 2]
    assert search["shown"] == 1
    assert search["shown_is_prefix"] is True
    assert search["error"] is None


def test_a_turn_without_a_search_has_no_searches_and_an_empty_answer_is_marked():
    record = agent_driver.run_question(
        _invoke_with([AIMessage(content="")], []), QUESTION, timeout_s=5
    )

    assert record["status"] == "empty"
    assert record["searches"] == []


def test_a_failing_search_tool_result_is_recorded_as_an_error_search():
    messages = [
        AIMessage(
            content="",
            tool_calls=[{"name": "search_documents", "args": {"query": "q"}, "id": "c1"}],
        ),
        ToolMessage(
            content="ERROR: document search timed out after 10 seconds.",
            tool_call_id="c1",
            name="search_documents",
        ),
        AIMessage(content="I could not search."),
    ]
    record = agent_driver.run_question(_invoke_with(messages, []), QUESTION, timeout_s=5)

    (search,) = record["searches"]
    assert search["chunks"] == []
    assert search["error"].startswith("ERROR: document search timed out")


def test_an_exception_becomes_an_error_record_and_does_not_raise():
    def invoke(question: str, question_id: str) -> list:
        raise ValueError("boom")

    record = agent_driver.run_question(invoke, QUESTION, timeout_s=5)

    assert record["status"] == "error"
    assert record["error"] == "ValueError: boom"


def test_a_slow_question_times_out_and_keeps_the_searches_it_already_made():
    def invoke(question: str, question_id: str) -> list:
        agent_driver._CAPTURE.get().append(
            {"query": "partial", "mode": "hybrid", "chunks": [CHUNK_2]}
        )
        time.sleep(2)
        return []

    record = agent_driver.run_question(invoke, QUESTION, timeout_s=0.2)

    assert record["status"] == "timeout"
    assert [s["query"] for s in record["searches"]] == ["partial"]
    assert record["searches"][0]["shown"] is None


def test_serve_writes_one_json_record_per_question_line():
    messages = _search_turn("What is X?", [], final="ok")
    out: list[str] = []
    agent_driver.serve(
        ['{"question_id": "q1", "type": "factual", "question": "What is X?"}', ""],
        out.append,
        _invoke_with(messages, [[CHUNK_1]]),
        timeout_s=5,
    )

    assert len(out) == 1
    assert out[0].endswith("\n")
    assert '"question_id": "q1"' in out[0]
