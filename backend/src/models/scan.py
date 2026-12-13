"""Guarded deserialisation of uploaded model artifacts.

A pickle runs code when it loads, through the callable a `__reduce__` names. Every such callable is
looked up by `Unpickler.find_class` first, so the loaders here refuse a denied module or name
there, before the callable is resolved and before it can run. The check is part of the load
itself: there is no separate scan whose view of the file could differ from what is loaded.

This is a deny list, so it is a fast reject for known payloads and not proof that a file is safe.
Allowed classes can still do harm in their constructors; contain that with a sandbox.
"""

import pickle
import pickletools
import zipfile
from pathlib import Path
from typing import Any


class UnsafePickleError(ValueError):
    """The artifact references a callable that a model file has no reason to use."""


# Modules whose every member is refused (the module itself and its submodules).
_DENIED_MODULES = frozenset(
    {
        "os", "posix", "nt", "posixpath", "ntpath", "subprocess", "sys", "socket", "ssl",
        "shutil", "importlib", "runpy", "pty", "ctypes", "webbrowser", "urllib", "http",
        "ftplib", "smtplib", "telnetlib", "xmlrpc", "requests", "httpx", "aiohttp", "pickle",
        "_pickle", "marshal", "code", "codeop", "pdb", "bdb", "platform", "tempfile", "signal",
        "multiprocessing", "threading", "_thread", "asyncio", "concurrent", "socketserver",
        "timeit", "trace", "profile", "cProfile", "types", "inspect", "gc", "resource", "fcntl",
        "msvcrt", "winreg", "_winapi", "commands", "popen2", "pexpect", "paramiko", "distutils",
        "setuptools", "pip", "numpy.f2py", "numpy.testing", "numpy.distutils", "torch.hub",
        "torch.utils.bottleneck", "torch.distributed", "pandas.io", "joblib.parallel",
    }
)  # fmt: skip

# Names refused in an otherwise allowed module: `builtins.eval` but not `builtins.set`.
_DENIED_NAMES = {
    "builtins": frozenset(
        {
            "eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr",
            "globals", "locals", "vars", "input", "breakpoint", "exit", "quit", "help",
        }
    ),
    "__builtin__": frozenset({"eval", "exec", "compile", "open", "execfile", "__import__"}),
    "operator": frozenset({"attrgetter", "methodcaller", "itemgetter"}),
    "functools": frozenset({"reduce"}),
    "numpy": frozenset({"load", "loadtxt", "genfromtxt", "fromfile", "memmap"}),
    "numpy.lib.npyio": frozenset({"load", "loadtxt", "genfromtxt", "fromfile"}),
    "pandas": frozenset({"read_pickle", "read_csv", "read_parquet", "read_json", "eval"}),
    "joblib": frozenset({"load", "dump"}),
    "joblib.numpy_pickle": frozenset({"load", "dump"}),
    "torch": frozenset({"load", "save", "jit.load"}),
    "torch.serialization": frozenset({"load", "save"}),
}  # fmt: skip


def is_denied(module: str, name: str) -> bool:
    """Whether `module.name` is a global an uploaded model must not reference."""
    parts = module.split(".")
    for end in range(1, len(parts) + 1):
        if ".".join(parts[:end]) in _DENIED_MODULES:
            return True
    return name in _DENIED_NAMES.get(module, ())


def _refuse(module: str, name: str) -> UnsafePickleError:
    return UnsafePickleError(
        f"The model file refers to {module}.{name}, which model files must not use. "
        "It was not loaded."
    )


class GuardedUnpickler(pickle.Unpickler):
    """`pickle.Unpickler` that refuses denied globals before resolving them."""

    def find_class(self, module: str, name: str) -> Any:
        if is_denied(module, name):
            raise _refuse(module, name)
        return super().find_class(module, name)


def load_pickle(path: Path) -> Any:
    """Load a plain pickle file, refusing denied globals."""
    with path.open("rb") as handle:
        return GuardedUnpickler(handle).load()


def load_joblib(path: Path) -> Any:
    """Load a joblib or plain pickle file, refusing denied globals.

    Joblib writes array bytes between the pickle opcodes, so the stream cannot be scanned
    separately. This reuses joblib's own unpickler and only adds the `find_class` check.
    Uses two joblib helpers that are not public, so a joblib upgrade is covered by the tests.
    """
    from joblib.numpy_pickle import NumpyUnpickler, _validate_fileobject_and_memmap

    class _GuardedNumpyUnpickler(NumpyUnpickler):
        def find_class(self, module: str, name: str) -> Any:
            if is_denied(module, name):
                raise _refuse(module, name)
            return super().find_class(module, name)

    filename = str(path)
    with (
        path.open("rb") as handle,
        _validate_fileobject_and_memmap(handle, filename, None) as (fobj, _),
    ):
        if isinstance(fobj, str):
            # Joblib older than 0.10: its loader reads companion files. Not supported.
            raise UnsafePickleError("This joblib file format is too old to load safely.")
        return _GuardedNumpyUnpickler(filename, fobj, True).load()


def _pickle_globals(data: bytes) -> list[tuple[str, str]]:
    """The (module, name) globals a standard pickle stream imports, found without loading it."""
    found: list[tuple[str, str]] = []
    strings: list[str] = []
    memo: dict[int, str] = {}
    for opcode, arg, _ in pickletools.genops(data):
        op = opcode.name
        if op in ("GLOBAL", "INST") and isinstance(arg, str):
            module, _, name = arg.partition(" ")
            found.append((module, name))
        elif op in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE") and isinstance(
            arg, str
        ):
            strings.append(arg)
        elif op == "MEMOIZE" and strings:
            memo[len(memo)] = strings[-1]
        elif op in ("BINPUT", "LONG_BINPUT") and strings:
            memo[arg] = strings[-1]
        elif op in ("BINGET", "LONG_BINGET") and arg in memo:
            strings.append(memo[arg])
        elif op == "STACK_GLOBAL":
            if len(strings) < 2:
                raise UnsafePickleError("The model file has an unreadable global reference.")
            found.append((strings[-2], strings[-1]))
    return found


def scan_torch_archive(path: Path) -> None:
    """Refuse a TorchScript archive whose pickle members name a denied global.

    `torch.jit.load` reads these members with its own unpickler, so this is a second check.
    """
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise UnsafePickleError("The .pt file is not a TorchScript archive.") from exc
    with archive:
        for member in archive.namelist():
            if not member.endswith((".pkl", ".pickle")):
                continue
            try:
                found = _pickle_globals(archive.read(member))
            except UnsafePickleError:
                raise
            except Exception as exc:
                raise UnsafePickleError(f"Could not scan {member} in the .pt file.") from exc
            for module, name in found:
                if is_denied(module, name):
                    raise _refuse(module, name)
