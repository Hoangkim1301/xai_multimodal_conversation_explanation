"""Output shaping, the shell environment and the local backend (real bash when available)."""

import json
import time

import pytest

from src.coding.execution import (
    HEAD_CHARS,
    MAX_OUTPUT_CHARS,
    TAIL_CHARS,
    ExecResult,
    LocalBackend,
    format_result,
    shell_environment,
    truncate_output,
)
from src.coding.shell import ShellNotFound, resolve_shell


def test_short_output_is_returned_whole():
    text = "x" * MAX_OUTPUT_CHARS
    assert truncate_output(text) == (text, False)


def test_long_output_keeps_head_and_tail_and_counts_the_cut():
    text = "A" * HEAD_CHARS + "M" * 2000 + "Z" * TAIL_CHARS
    cut, truncated = truncate_output(text)
    assert truncated
    assert cut.startswith("A" * HEAD_CHARS)
    assert cut.endswith("Z" * TAIL_CHARS)
    assert "<elided_chars>2000 characters elided</elided_chars>" in cut
    assert "M" not in cut


def test_format_result_is_json_with_a_warning_only_when_cut():
    short = json.loads(format_result(ExecResult(0, "hi\n")))
    assert short == {"returncode": 0, "output": "hi\n", "exception_info": ""}
    long = json.loads(format_result(ExecResult(0, "x" * (MAX_OUTPUT_CHARS + 1))))
    assert "warning" in long


def test_shell_environment_drops_secrets_and_keeps_path():
    env = shell_environment(
        {
            "PATH": "/usr/bin",
            "LLM_API_KEY": "secret",
            "LANGFUSE_SECRET_KEY": "secret",
            "RAG_DATABASE_URL": "postgresql://u:p@h/db",
            "SystemRoot": "C:\\Windows",
        }
    )
    assert env["PATH"] == "/usr/bin"
    assert env["SystemRoot"] == "C:\\Windows"
    assert "LLM_API_KEY" not in env and "LANGFUSE_SECRET_KEY" not in env
    assert "RAG_DATABASE_URL" not in env
    assert env["PAGER"] == "cat" and env["TQDM_DISABLE"] == "1"


try:
    _SHELL = resolve_shell()
except ShellNotFound:
    _SHELL = ""

needs_bash = pytest.mark.skipif(not _SHELL, reason="no bash on this machine")


@needs_bash
def test_runs_in_the_given_folder_and_returns_output(tmp_path):
    result = LocalBackend(_SHELL).run("echo hello && pwd", tmp_path, 20)
    assert result.returncode == 0
    assert "hello" in result.output
    assert tmp_path.name in result.output


@needs_bash
def test_nonzero_exit_and_stderr_are_reported(tmp_path):
    result = LocalBackend(_SHELL).run("echo oops 1>&2; exit 3", tmp_path, 20)
    assert result.returncode == 3
    assert "oops" in result.output


@needs_bash
def test_each_call_is_a_fresh_shell(tmp_path):
    backend = LocalBackend(_SHELL)
    backend.run("export KEEP=1; cd /", tmp_path, 20)
    result = backend.run('echo "[${KEEP:-unset}]"', tmp_path, 20)
    assert "[unset]" in result.output


@needs_bash
def test_secrets_of_this_process_do_not_reach_the_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "super-secret")
    result = LocalBackend(_SHELL).run('echo "[${LLM_API_KEY:-none}]"', tmp_path, 20)
    assert "[none]" in result.output
    assert "super-secret" not in result.output


@needs_bash
def test_timeout_kills_the_command_and_says_so(tmp_path):
    start = time.monotonic()
    result = LocalBackend(_SHELL).run("echo started; sleep 30", tmp_path, 1)
    assert time.monotonic() - start < 15
    assert result.returncode == -1
    assert "timed out after 1 seconds" in result.exception_info
    assert "started" in result.output


@needs_bash
def test_stdin_is_closed_so_interactive_commands_do_not_hang(tmp_path):
    result = LocalBackend(_SHELL).run("read line; echo got=[$line]", tmp_path, 10)
    assert "got=[]" in result.output


def test_a_missing_shell_is_a_result_not_an_exception(tmp_path):
    result = LocalBackend(str(tmp_path / "no-such-bash")).run("echo hi", tmp_path, 5)
    assert result.returncode == -1
    assert "could not start the shell" in result.exception_info
