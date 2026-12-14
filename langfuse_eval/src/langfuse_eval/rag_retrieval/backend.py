"""Client for the backend retrieval entry (``python -m src.rag.retrieval_eval``).

``langfuse_eval`` never imports backend code. A run starts one ``serve`` process in ``backend/``
and sends it one JSON request per line; the process keeps the store and embedder open for the
whole run. Its stderr (logs) is left on the console.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langfuse_eval.rag_retrieval.questions import PACKAGE_ROOT

DEFAULT_BACKEND_DIR = PACKAGE_ROOT.parent / "backend"
_UTF8_ENV = {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


class RetrievalError(RuntimeError):
    """The backend refused a request, or the retrieval process is gone."""


def _env(extra: Mapping[str, str] | None) -> dict[str, str]:
    env = {**os.environ, **_UTF8_ENV}
    if extra:
        env.update(extra)
    return env


class RetrievalServer:
    """Context manager around one ``serve`` process. ``retrieve`` returns the backend reply."""

    def __init__(
        self,
        *,
        backend_dir: Path = DEFAULT_BACKEND_DIR,
        python: str = sys.executable,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._backend_dir = backend_dir
        self._python = python
        self._env = _env(env)
        self._process: subprocess.Popen[str] | None = None

    def __enter__(self) -> RetrievalServer:
        self._process = subprocess.Popen(  # noqa: S603 - fixed argv, configured interpreter
            [self._python, "-m", "src.rag.retrieval_eval", "serve"],
            cwd=str(self._backend_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=self._env,
            bufsize=1,
        )
        return self

    def __exit__(self, *exc_info: object) -> None:
        process = self._process
        if process is None:
            return
        if process.stdin is not None:
            process.stdin.close()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
        self._process = None

    def retrieve(self, request: Mapping[str, Any]) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise RetrievalError("the retrieval server is not running")
        process.stdin.write(json.dumps(dict(request)) + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise RetrievalError(f"retrieval process exited (code {process.poll()})")
        reply = json.loads(line)
        if "error" in reply:
            raise RetrievalError(str(reply["error"]))
        return reply


def ingest_corpus(
    *,
    directory: Path,
    scope: str,
    parser: str,
    chunker: str,
    manifest: Path,
    backend_dir: Path = DEFAULT_BACKEND_DIR,
    python: str = sys.executable,
    env: Mapping[str, str] | None = None,
) -> int:
    """Run the backend ingest for one eval configuration; returns its exit code."""
    completed = subprocess.run(  # noqa: S603 - fixed argv, configured interpreter
        [
            python,
            "-m",
            "src.rag.retrieval_eval",
            "ingest",
            str(directory),
            "--scope",
            scope,
            "--parser",
            parser,
            "--chunker",
            chunker,
            "--manifest",
            str(manifest),
        ],
        cwd=str(backend_dir),
        env=_env(env),
        check=False,
    )
    return completed.returncode
