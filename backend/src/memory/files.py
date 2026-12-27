"""The memory commands on a folder of plain files (docs/adr/0014).

The command set and the result texts follow Anthropic's memory tool (``memory_20250818``): view,
create, str_replace, insert, delete, rename on paths under ``/memories``. This is our own code, with
no Anthropic dependency. Pure Python: no LangChain, no settings. Every failure is a string the model
can read; nothing raises out of ``MemoryFiles.run``.
"""

import shutil
from pathlib import Path

ROOT = "/memories"
COMMANDS = ("view", "create", "str_replace", "insert", "delete", "rename")
LISTING_DEPTH = 2


class Refused(Exception):
    """A refused command; the message goes to the model."""


class MemoryFiles:
    """Memory commands over ``root``, the folder that ``/memories`` maps to."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def run(self, command: dict) -> str:
        name = command.get("command")
        if name not in COMMANDS:
            return f"Error: Unknown command {name!r}. Use one of: {', '.join(COMMANDS)}."
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            return getattr(self, f"_{name}")(command)
        except Refused as exc:
            return str(exc)
        except OSError as exc:
            return f"Error: {type(exc).__name__}: {exc.strerror or exc}"

    # -- paths -------------------------------------------------------------------------------

    def _resolve(self, virtual: str | None) -> Path:
        """The real path for a ``/memories/...`` path, or a refusal. Never leaves the root."""
        if not virtual or not isinstance(virtual, str):
            raise Refused("Error: `path` is required.")
        parts = virtual.split("/")
        if (
            virtual != ROOT
            and not virtual.startswith(ROOT + "/")
            or "\\" in virtual
            or ".." in parts
        ):
            raise Refused(f"Error: The path {virtual} must be inside {ROOT}.")
        real = self.root.joinpath(*[p for p in parts[2:] if p])
        root = self.root.resolve()
        if not real.resolve().is_relative_to(root):
            raise Refused(f"Error: The path {virtual} must be inside {ROOT}.")
        return real

    def _is_root(self, real: Path) -> bool:
        return real.resolve() == self.root.resolve()

    # -- commands ----------------------------------------------------------------------------

    def _view(self, command: dict) -> str:
        virtual = command.get("path")
        real = self._resolve(virtual)
        if not real.exists():
            return f"The path {virtual} does not exist. Please provide a valid path."
        if real.is_dir():
            return self._listing(virtual, real)
        lines = real.read_text(encoding="utf-8").splitlines()
        start, end = 1, len(lines)
        view_range = command.get("view_range")
        if view_range:
            start = max(int(view_range[0]), 1)
            end = len(lines) if int(view_range[-1]) == -1 else int(view_range[-1])
            if start > len(lines) or end < start:
                return f"Error: Invalid `view_range` {view_range}. The file has {len(lines)} lines."
        body = "\n".join(f"{n:6d}\t{lines[n - 1]}" for n in range(start, min(end, len(lines)) + 1))
        return f"Here's the content of {virtual} with line numbers:\n{body}"

    def _listing(self, virtual: str, real: Path) -> str:
        entries = [f"{virtual.rstrip('/')}/"]

        def walk(folder: Path, shown: str, depth: int) -> None:
            for child in sorted(folder.iterdir()):
                if child.name.startswith("."):
                    continue
                path = f"{shown.rstrip('/')}/{child.name}"
                entries.append(path + ("/" if child.is_dir() else ""))
                if child.is_dir() and depth < LISTING_DEPTH:
                    walk(child, path, depth + 1)

        walk(real, virtual, 1)
        return (
            f"Here're the files and directories up to {LISTING_DEPTH} levels deep in {virtual}, "
            "excluding hidden items:\n" + "\n".join(entries)
        )

    def _create(self, command: dict) -> str:
        virtual = command.get("path")
        real = self._resolve(virtual)
        if self._is_root(real) or real.is_dir():
            return f"Error: {virtual} is a directory."
        if real.exists():
            return f"Error: File {virtual} already exists. Use str_replace, insert or delete."
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_text(command.get("file_text") or "", encoding="utf-8")
        return f"File created successfully at: {virtual}"

    def _file(self, virtual: str | None) -> tuple[Path, str]:
        real = self._resolve(virtual)
        if not real.is_file():
            raise Refused(f"Error: The path {virtual} does not exist or is not a file.")
        return real, real.read_text(encoding="utf-8")

    def _str_replace(self, command: dict) -> str:
        virtual = command.get("path")
        real, text = self._file(virtual)
        old, new = command.get("old_str") or "", command.get("new_str") or ""
        count = text.count(old) if old else 0
        if count == 0:
            return (
                f"No replacement was performed, old_str `{old}` did not appear verbatim "
                f"in {virtual}."
            )
        if count > 1:
            lines = [str(n) for n, line in enumerate(text.splitlines(), 1) if old in line]
            return (
                f"No replacement was performed. Multiple occurrences of old_str `{old}` in "
                f"lines: {', '.join(lines)}. Please ensure it is unique."
            )
        real.write_text(text.replace(old, new, 1), encoding="utf-8")
        line = text[: text.index(old)].count("\n") + 1
        first = text.replace(old, new, 1).splitlines()[line - 1 : line]
        return f"The memory file has been edited. Line {line}: {first[0] if first else ''}"

    def _insert(self, command: dict) -> str:
        virtual = command.get("path")
        real, text = self._file(virtual)
        lines = text.splitlines()
        at = command.get("insert_line")
        if not isinstance(at, int) or not 0 <= at <= len(lines):
            return (
                f"Error: Invalid `insert_line` parameter: {at}. "
                f"It should be within the range of lines of the file: [0, {len(lines)}]"
            )
        lines[at:at] = (command.get("insert_text") or "").splitlines()
        real.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return f"The file {virtual} has been edited."

    def _delete(self, command: dict) -> str:
        virtual = command.get("path")
        real = self._resolve(virtual)
        if self._is_root(real):
            return f"Error: {ROOT} itself cannot be deleted."
        if not real.exists():
            return f"The path {virtual} does not exist"
        if real.is_dir():
            shutil.rmtree(real)
        else:
            real.unlink()
        return f"Successfully deleted {virtual}"

    def _rename(self, command: dict) -> str:
        old_virtual, new_virtual = command.get("old_path"), command.get("new_path")
        old, new = self._resolve(old_virtual), self._resolve(new_virtual)
        if self._is_root(old) or self._is_root(new):
            return f"Error: {ROOT} itself cannot be renamed."
        if not old.exists():
            return f"Error: The path {old_virtual} does not exist."
        if new.exists():
            return f"Error: The destination {new_virtual} already exists."
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)
        return f"Successfully renamed {old_virtual} to {new_virtual}"
