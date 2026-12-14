"""Run one bash command and shape its result for the model.

``ExecBackend`` is the seam: ``LocalBackend`` runs on this machine; a container backend (for
Terminal-Bench) can implement the same ``run`` later. The result format follows mini-swe-agent:
``{"returncode", "output", "exception_info"}``, with long output cut to its start and end.
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

MAX_OUTPUT_CHARS = 10_000
"""Output at or under this size is returned whole; longer output keeps its start and end."""

HEAD_CHARS = TAIL_CHARS = 5_000

TRUNCATION_WARNING = (
    "The output was too long, so the middle was cut. Re-run with grep, head, tail or sed -n to "
    "see the part you need."
)

KILLED_RETURNCODE = -1

# Only these variables reach the shell, so the LLM key, Langfuse keys and database URLs of this
# process cannot be printed by a command. PATH is kept so python, git and pip are found.
_ENV_ALLOWLIST = (
    "PATH",
    "HOME",
    "USER",
    "USERNAME",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "TMP",
    "TEMP",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
)

# From mini-swe-agent: no pagers or progress bars, which would hang or flood the output.
_ENV_FIXED = {
    "PAGER": "cat",
    "MANPAGER": "cat",
    "GIT_PAGER": "cat",
    "LESS": "-R",
    "PIP_PROGRESS_BAR": "off",
    "TQDM_DISABLE": "1",
    "PYTHONUNBUFFERED": "1",
}


@dataclass(frozen=True)
class ExecResult:
    returncode: int
    output: str
    exception_info: str = ""


class ExecBackend(Protocol):
    def run(self, command: str, cwd: Path, timeout_s: float) -> ExecResult: ...


def shell_environment(source: dict[str, str] | None = None) -> dict[str, str]:
    """The minimal environment of the shell: the allowlist, then the fixed settings."""
    source = os.environ if source is None else source
    wanted = {name.upper() for name in _ENV_ALLOWLIST}
    env = {name: value for name, value in source.items() if name.upper() in wanted}
    env.update(_ENV_FIXED)
    return env


class LocalBackend:
    """Runs ``bash -c <command>`` on this machine, in its own process group."""

    def __init__(self, shell: str) -> None:
        self.shell = shell

    def run(self, command: str, cwd: Path, timeout_s: float) -> ExecResult:
        try:
            process = subprocess.Popen(  # noqa: S603 - the model's command is the point of the tool
                [self.shell, "-c", command],
                cwd=str(cwd),
                env=shell_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **_group_kwargs(),
            )
        except OSError as exc:
            return ExecResult(KILLED_RETURNCODE, "", f"could not start the shell: {exc}")
        try:
            output, _ = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            kill_process_tree(process)
            output = _drain(process)
            return ExecResult(
                KILLED_RETURNCODE,
                output,
                f"The command timed out after {timeout_s:g} seconds and was stopped. Run long "
                "jobs in the background (command &) and poll their log.",
            )
        return ExecResult(process.returncode, output or "")


def _group_kwargs() -> dict:
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_process_tree(process: subprocess.Popen) -> None:
    """Stop the shell and every process it started (a timeout must not leave servers behind)."""
    if sys.platform == "win32":
        subprocess.run(  # noqa: S603 - fixed system command
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],  # noqa: S607
            capture_output=True,
            check=False,
        )
        return
    import signal

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def _drain(process: subprocess.Popen) -> str:
    try:
        output, _ = process.communicate(timeout=5)
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return ""
    return output or ""


def truncate_output(output: str) -> tuple[str, bool]:
    """The output, or its first and last 5000 characters with a note on what was cut."""
    if len(output) <= MAX_OUTPUT_CHARS:
        return output, False
    elided = len(output) - HEAD_CHARS - TAIL_CHARS
    cut = f"{output[:HEAD_CHARS]}\n<elided_chars>{elided} characters elided</elided_chars>\n"
    return cut + output[-TAIL_CHARS:], True


def format_result(result: ExecResult) -> str:
    """The JSON string the model reads."""
    output, truncated = truncate_output(result.output)
    payload = {
        "returncode": result.returncode,
        "output": output,
        "exception_info": result.exception_info,
    }
    if truncated:
        payload["warning"] = TRUNCATION_WARNING
    return json.dumps(payload, ensure_ascii=False)
