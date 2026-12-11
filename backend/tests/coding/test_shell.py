"""Finding bash: Git Bash on Windows (never the WSL launcher), /bin/bash elsewhere."""

from pathlib import Path

import pytest

from src.coding import shell
from src.coding.shell import ShellNotFound, resolve_shell


def test_override_that_exists_is_used(tmp_path):
    fake = tmp_path / "bash"
    fake.write_text("")
    assert resolve_shell(str(fake)) == str(fake)


def test_override_that_is_missing_is_an_error(tmp_path):
    with pytest.raises(ShellNotFound, match="CODING_SHELL"):
        resolve_shell(str(tmp_path / "nope"))


def test_windows_uses_git_bash_from_program_files(tmp_path, monkeypatch):
    bash = tmp_path / "Git" / "bin" / "bash.exe"
    bash.parent.mkdir(parents=True)
    bash.write_text("")
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr(shell.shutil, "which", lambda name: None)
    assert resolve_shell(platform="win32") == str(bash)


def test_windows_never_uses_bash_from_the_path(tmp_path, monkeypatch):
    # The WSL launcher is what `which bash` finds on Windows; it must not be picked up.
    for name in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(shell.shutil, "which", lambda name: "C:\\Windows\\System32\\bash.exe")
    with pytest.raises(ShellNotFound, match="Git Bash"):
        resolve_shell(platform="win32")


def test_windows_finds_git_bash_next_to_git(tmp_path, monkeypatch):
    for name in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "MyGit"
    (root / "cmd").mkdir(parents=True)
    (root / "bin").mkdir()
    (root / "cmd" / "git.exe").write_text("")
    (root / "bin" / "bash.exe").write_text("")
    monkeypatch.setattr(shell.shutil, "which", lambda name: str(root / "cmd" / "git.exe"))
    assert resolve_shell(platform="win32") == str(root / "bin" / "bash.exe")


def test_linux_prefers_bin_bash(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda self: self.as_posix() == "/bin/bash")
    assert resolve_shell(platform="linux") == "/bin/bash"


def test_linux_falls_back_to_the_path(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    monkeypatch.setattr(shell.shutil, "which", lambda name: "/opt/bin/bash")
    assert resolve_shell(platform="linux") == "/opt/bin/bash"


def test_linux_without_bash_is_an_error(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    monkeypatch.setattr(shell.shutil, "which", lambda name: None)
    with pytest.raises(ShellNotFound):
        resolve_shell(platform="linux")
