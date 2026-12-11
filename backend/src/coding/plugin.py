"""Coding plugin entry (``PLUGIN``): one ``bash`` tool. The agent registry imports this module
only when ``CODING_ENABLED`` is true, so with the flag off nothing here is loaded.

The tool runs commands on this machine, in a private folder per chat thread under
``CODING_WORKSPACE``. It is bash only, like mini-swe-agent: reading, writing and editing files
are done with shell commands. The execution backend is replaceable (``set_backend``).
"""

import hashlib
import logging
import re
import sys
import threading
from pathlib import Path

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from src.agent.plugins import Plugin, PluginUnavailable
from src.coding.execution import ExecBackend, ExecResult, LocalBackend, format_result
from src.coding.shell import ShellNotFound, resolve_shell
from src.config.settings import settings

logger = logging.getLogger(__name__)

TOOL_NAME = "bash"

_SAFE_THREAD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_NO_THREAD = "no-thread"

_backend: ExecBackend | None = None
_workspace: Path | None = None
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def set_backend(backend: ExecBackend | None, workspace: Path | None) -> None:
    """Choose where commands run. The startup check sets a ``LocalBackend``; tests and a later
    container backend call this directly."""
    global _backend, _workspace
    _backend, _workspace = backend, workspace


def thread_directory(workspace: Path, thread_id: str | None) -> Path:
    """The chat thread's own working folder (created). A thread id that is not a plain name,
    such as one with path separators, becomes a short hash, so it cannot leave the workspace."""
    name = _NO_THREAD
    if thread_id:
        name = (
            thread_id
            if _SAFE_THREAD_ID.fullmatch(thread_id)
            else "t-" + hashlib.sha256(thread_id.encode()).hexdigest()[:16]
        )
    path = workspace / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def run_bash(command: str, thread_id: str | None) -> str:
    """Run one command in the thread's folder and return the JSON result. Never raises: a
    failure is a result the model can read."""
    backend, workspace = _backend, _workspace
    if backend is None or workspace is None:
        return format_result(ExecResult(-1, "", "The bash tool is not ready on this server."))
    if not command.strip():
        return format_result(ExecResult(-1, "", "The command is empty."))
    try:
        cwd = thread_directory(workspace, thread_id)
        # One command at a time per thread: ToolNode may run parallel tool calls.
        with _lock_for(str(cwd)):
            result = backend.run(command, cwd, settings.coding_command_timeout_s)
    except Exception as exc:  # a failed call must not end the turn
        logger.exception("bash tool failed")
        result = ExecResult(-1, "", f"{type(exc).__name__}: {exc}")
    return format_result(result)


def _describe() -> str:
    system = "Windows (commands run in Git Bash)" if sys.platform == "win32" else sys.platform
    return (
        "Run one bash command and return its returncode and output. Argument: command, the bash "
        "command line. Each call starts a new shell in this chat's own working folder, so cd and "
        "variables do not carry over; start with `cd dir && ...` when needed. Files you create "
        f"stay in that folder between calls. System: {system}. A call stops after "
        f"{settings.coding_command_timeout_s:g} seconds, and long output is cut to its start and "
        "end. Use it for coding tasks only, never to answer questions about uploaded models."
    )


@tool(TOOL_NAME, description=_describe())
def bash(command: str, runtime: ToolRuntime) -> str:
    return run_bash(command, getattr(runtime.context, "thread_id", None))


def _startup_check() -> None:
    """Enable the tool only when it can run: a workspace, outside the upload store, and bash."""
    raw = settings.coding_workspace.strip()
    if not raw:
        raise PluginUnavailable("CODING_WORKSPACE is not set")
    workspace = Path(raw).expanduser()
    if not workspace.is_absolute():
        raise PluginUnavailable(f"CODING_WORKSPACE must be an absolute path, got {raw!r}")
    workspace = workspace.resolve()
    uploads = Path(settings.upload_dir).resolve()
    if workspace == uploads or uploads in workspace.parents or workspace in uploads.parents:
        raise PluginUnavailable("CODING_WORKSPACE must not contain or sit inside UPLOAD_DIR")
    try:
        shell = resolve_shell(settings.coding_shell)
    except ShellNotFound as exc:
        raise PluginUnavailable(str(exc)) from exc
    try:
        workspace.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PluginUnavailable(f"CODING_WORKSPACE cannot be created: {exc}") from exc
    set_backend(LocalBackend(shell), workspace)
    logger.info("coding plugin ready: shell %s, workspace %s", shell, workspace)


PLUGIN = Plugin(
    name="coding",
    tools=[bash],
    skill=(
        "Coding: the bash tool runs shell commands in this chat's working folder. Use it for "
        "coding tasks, not for questions about the uploaded models."
    ),
    startup_check=_startup_check,
)
