"""Run the SIMXAI agent over the answerable questions and log every document search (JSONL).

Two logs, both one JSON record per question:

* the agent log: the real agent graph, driven in a backend subprocess (``agent_driver``); every
  ``search_documents`` call with its query and ranked chunks;
* the single-query log: the same retrieval configuration called directly, one query per question,
  through ``RetrievalServer`` (no agent). It is the baseline of ``agent-report``.

The agent run resumes: question ids already in the log are skipped, so a crash or a stopped run
continues where it left off. Environment values are passed to the subprocess and never printed;
``missing_env`` reports only the names that are absent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from langfuse_eval.rag_retrieval.backend import DEFAULT_BACKEND_DIR, RetrievalServer
from langfuse_eval.rag_retrieval.experiment import RunConfig, request_for
from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT, Question

EVAL_SCOPE = "eval-vlm-structure"
"""The ingested configuration the agent searches: VLM parse, structure chunker."""

EVAL_RAG_ENV: Mapping[str, str] = {
    "RAG_ENABLED": "true",
    "RAG_RETRIEVER": "hybrid",
    "RAG_RERANKER": "none",
    "RAG_TOP_K": "10",
    "RAG_RRF_K": "60",
    "RAG_CHUNKER": "structure",
    "RAG_EMBED_MODEL": "bge-m3",
    "RAG_EMBED_DIM": "1024",
    # A cold store open can exceed the production 10 s; a timeout here would be an artefact.
    "RAG_TOOL_TIMEOUT_S": "60",
    # Tracing off for the eval run: the agent's Langfuse traces are not needed for retrieval.
    "LANGFUSE_PUBLIC_KEY": "",
    "LANGFUSE_SECRET_KEY": "",
    "LANGFUSE_HOST": "",
    "LANGFUSE_BASE_URL": "",
}
REQUIRED_ENV = ("RAG_DATABASE_URL", "LLM_BASE_URL", "LLM_API_KEY", "AGENT_MODEL")
SINGLE_QUERY = RunConfig(scope=EVAL_SCOPE, retriever="hybrid", reranker="none", top_k=10)
DEFAULT_TIMEOUT_S = 300.0


def missing_env(environ: Mapping[str, str] | None = None) -> list[str]:
    """Names of the settings the run needs that are not set. Values are never returned."""
    source = os.environ if environ is None else environ
    return [name for name in REQUIRED_ENV if not str(source.get(name, "")).strip()]


def agent_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The subprocess environment: the caller's settings plus the fixed eval RAG configuration."""
    env = {**(os.environ if base is None else base), **EVAL_RAG_ENV}
    package_src = str(PACKAGE_ROOT / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (package_src, env.get("PYTHONPATH", "")) if part
    )
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def load_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _question_record(question: Question) -> dict[str, Any]:
    return {"question_id": question.id, "type": question.type, "question": question.question}


def pending(questions: Sequence[Question], out_path: Path) -> list[Question]:
    done = {record["question_id"] for record in load_log(out_path)}
    return [q for q in questions if q.id not in done]


def run_agent(
    questions: Sequence[Question],
    *,
    out_path: Path,
    scope: str = EVAL_SCOPE,
    backend_dir: Path = DEFAULT_BACKEND_DIR,
    python: str = sys.executable,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Run the agent on the questions not yet in ``out_path``; append one record each."""
    todo = pending(questions, out_path)
    counts: dict[str, int] = {}
    if not todo:
        return counts
    out_path.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(  # noqa: S603 - fixed argv, configured interpreter
        [
            python,
            "-m",
            "langfuse_eval.rag_retrieval.agent_driver",
            "--scope",
            scope,
            "--timeout-s",
            str(timeout_s),
        ],
        cwd=str(backend_dir),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=agent_env(base_env),
        bufsize=1,
    )
    if process.stdin is None or process.stdout is None:
        raise RuntimeError("agent driver pipes are not available")

    def feed() -> None:
        for question in todo:
            process.stdin.write(json.dumps(_question_record(question), ensure_ascii=False) + "\n")
            process.stdin.flush()
        process.stdin.close()

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    with out_path.open("a", encoding="utf-8") as sink:
        for line in process.stdout:
            if not line.strip():
                continue
            record = json.loads(line)
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            counts[record["status"]] = counts.get(record["status"], 0) + 1
            print(
                f"{record['question_id']} {record['status']} "
                f"searches={len(record.get('searches', []))} {record['elapsed_s']}s",
                file=sys.stderr,
                flush=True,
            )
    code = process.wait()
    if code != 0:
        raise RuntimeError(f"agent driver exited with code {code}; rerun to resume")
    return counts


def run_single_query(
    questions: Sequence[Question],
    *,
    out_path: Path,
    backend_dir: Path = DEFAULT_BACKEND_DIR,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Baseline log: the retriever on each question's raw text, hybrid with top 10, no agent."""
    todo = pending(questions, out_path)
    counts: dict[str, int] = {}
    if not todo:
        return counts
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = agent_env(base_env)
    with (
        RetrievalServer(backend_dir=backend_dir, env=env) as server,
        out_path.open("a", encoding="utf-8") as sink,
    ):
        for question in todo:
            reply = server.retrieve(request_for(SINGLE_QUERY, question.question))
            record = {
                **_question_record(question),
                "status": "ok",
                "error": None,
                "searches": [
                    {
                        "query": question.question,
                        "mode": reply["mode"],
                        "chunks": reply["chunks"],
                        "shown": None,
                        "error": None,
                    }
                ],
            }
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            counts["ok"] = counts.get("ok", 0) + 1
    return counts


def iter_questions(questions: Iterable[Question], limit: int | None) -> list[Question]:
    """Answerable questions in file order, optionally the first ``limit`` (a smoke run)."""
    answerable = [q for q in questions if q.answerable]
    return answerable[:limit] if limit else answerable
