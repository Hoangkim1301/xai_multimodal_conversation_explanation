"""Coding-agent backend: one CLI call per payload in an empty temp directory.

The command (default ``claude -p``) reads the prompt on stdin and prints JSON. Isolation limit:
the temp dir is empty, but a CLI agent with file tools could still read absolute paths; run it
with tools disabled or read-only permissions (SCENARIO_GEN_AGENT_CMD) for paper runs.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_CMD = "claude -p"  # the only agent tested; SCENARIO_GEN_AGENT_CMD overrides



def first_json(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError("no JSON object in agent output")


class CodingAgentBackend:
    def __init__(self, command: str | None = None, timeout: int = 300) -> None:
        self.command = command or os.environ.get("SCENARIO_GEN_AGENT_CMD", DEFAULT_CMD)
        self.timeout = timeout
        self.name = f"coding-agent:{self.command}"

    @staticmethod
    def available(command: str | None = None) -> bool:
        import shutil

        cmd = command or os.environ.get("SCENARIO_GEN_AGENT_CMD", DEFAULT_CMD)
        return shutil.which(shlex.split(cmd)[0]) is not None

    def _run(self, prompt_file: str, spec: dict[str, Any]) -> dict[str, Any]:
        template = (PROMPTS / prompt_file).read_text(encoding="utf-8")
        prompt = template.replace("{{SPEC}}", json.dumps(spec, indent=2, ensure_ascii=False))
        env = {k: v for k, v in os.environ.items() if "API_KEY" not in k and "SECRET" not in k}
        argv = shlex.split(self.command)
        with tempfile.TemporaryDirectory(
            prefix="scenario_gen_", ignore_cleanup_errors=True
        ) as sandbox:
            proc = subprocess.run(
                argv, input=prompt, cwd=sandbox, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=self.timeout, check=False, env=env,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"agent exited {proc.returncode}: {proc.stderr[-300:]}")
        return first_json(proc.stdout)

    def turns(self, spec: dict[str, Any]) -> list[str]:
        turns = self._run("generate.md", spec).get("turns")
        if not isinstance(turns, list) or not all(isinstance(t, str) for t in turns):
            raise ValueError("agent returned no list of strings under 'turns'")
        return turns

    def reference(self, spec: dict[str, Any]) -> str:
        answer = self._run("reference.md", spec).get("answer")
        if not isinstance(answer, str):
            raise ValueError("agent returned no 'answer' string")
        return answer


def agent_status() -> dict[str, Any]:
    """Which coding agent the workflow will use, and whether it is on PATH."""
    command = os.environ.get("SCENARIO_GEN_AGENT_CMD", DEFAULT_CMD)
    return {"command": command, "found": CodingAgentBackend.available(command)}
