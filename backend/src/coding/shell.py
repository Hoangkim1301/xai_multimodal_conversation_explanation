"""Find the bash executable the coding tool runs commands with.

Always bash, on every system, so the model writes one kind of command. On Linux and macOS that is
``/bin/bash``. On Windows it is Git Bash. ``bash.exe`` on the Windows PATH is never used: it is
usually the WSL launcher (``C:\\Windows\\System32\\bash.exe``), which runs a different machine's
file system.
"""

import os
import shutil
import sys
from pathlib import Path


class ShellNotFound(Exception):
    """No usable bash was found; the message says what to set."""


def resolve_shell(override: str = "", *, platform: str | None = None) -> str:
    """The bash path to use: ``override`` (``CODING_SHELL``) first, then the system default."""
    platform = platform or sys.platform
    if override.strip():
        path = Path(override.strip())
        if not path.is_file():
            raise ShellNotFound(f"CODING_SHELL points to a file that does not exist: {path}")
        return str(path)
    if platform == "win32":
        return _git_bash()
    for candidate in ("/bin/bash", "/usr/bin/bash"):
        if Path(candidate).is_file():
            return candidate
    found = shutil.which("bash")
    if found:
        return found
    raise ShellNotFound("bash was not found. Install it or set CODING_SHELL to its path.")


def _git_bash() -> str:
    for candidate in _git_bash_candidates():
        if candidate.is_file():
            return str(candidate)
    raise ShellNotFound(
        "Git Bash was not found. Install Git for Windows or set CODING_SHELL to its bash.exe "
        "(for example C:\\Program Files\\Git\\bin\\bash.exe). bash.exe on the PATH is the WSL "
        "launcher and is not used."
    )


def _git_bash_candidates() -> list[Path]:
    candidates: list[Path] = []
    for variable in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        base = os.environ.get(variable)
        if base:
            candidates.append(Path(base) / "Git" / "bin" / "bash.exe")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(Path(local) / "Programs" / "Git" / "bin" / "bash.exe")
    git = shutil.which("git")
    if git:
        # <root>\cmd\git.exe or <root>\bin\git.exe -> <root>\bin\bash.exe
        candidates.append(Path(git).resolve().parent.parent / "bin" / "bash.exe")
    return candidates
