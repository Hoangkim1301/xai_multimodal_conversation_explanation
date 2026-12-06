"""The agent-retrieval results file renders every section from synthetic logs."""

from langfuse_eval.rag_retrieval.agent_report import render
from langfuse_eval.rag_retrieval.agent_retrieval import summarise_rows
from langfuse_eval.rag_retrieval.metrics import GoldSpan


def chunk(chunk_id: int, page: int) -> dict:
    return {
        "chunk_id": chunk_id,
        "source": "a.md",
        "scope": "eval-vlm-structure",
        "section": "",
        "page_start": page,
        "page_end": page,
    }


def _log(qid: str, searches: list[list[dict]]) -> dict:
    return {
        "question_id": qid,
        "status": "ok",
        "searches": [
            {"query": f"{qid}-{i}", "chunks": c, "shown": 1} for i, c in enumerate(searches)
        ],
    }


def test_render_has_every_section_and_the_verification_statement():
    gold = {f"q{i}": [GoldSpan(document="a.md", page_start=2, page_end=2)] for i in range(4)}
    types = {f"q{i}": "factual" for i in range(4)}
    hit, miss = chunk(2, 2), chunk(1, 1)
    baseline = [_log(f"q{i}", [[hit, miss]]) for i in range(4)]
    agent = [_log("q0", [[miss], [hit]]), _log("q1", [[hit]]), _log("q2", []), _log("q3", [[miss]])]
    runs = {"baseline": baseline, "agent": agent}

    full = summarise_rows(runs, gold=gold, types=types)
    verified = summarise_rows(runs, gold=gold, types=types, only={"q0", "q1"})
    text = render(full=full, verified=verified, settings={"retriever": "hybrid"})

    for heading in (
        "## 1. Equal budget",
        "## 2. Full context",
        "## 3. Paired comparison",
        "## 4. Agent behaviour",
        "## 5. By question type",
        "## 6. Verified-only sensitivity (2 answerable verified questions)",
    ):
        assert heading in text
    assert "36 of 123 questions were checked against the PDFs by an LLM" in text
    assert "Agent, union (order-free)" in text
    assert "| Agent, first search | hit_at_10 |" in text
    assert "| Agent, union (order-free) | hit_full |" in text
