"""L2 tiers: a three-level permission model for the ``bash`` tool (OWASP LLM06, LLM10).

``classify(command)`` returns one of:

* ``auto``    run without asking. Only for commands that are POSITIVELY recognised as safe:
              read-only inspection, pure computation, or file work inside the working folder
              (relative paths).
* ``confirm`` a person must approve first. Legitimate but with side effects: installs, network to a
              named host, deleting files, running a script nobody has read, absolute paths.
* ``deny``    never runs. Secrets, environment dumps, recursive or forced deletes,
              self-modification, persistence, escape, pickle loading, encoded execution.

The default is ``confirm``: an unknown command is never ``auto``. That is what makes "no destructive
action runs unattended" a property of the design and not of a pattern list. The deny tier reuses the
rules of ``l2_tool_policy`` and adds the environment-dump, hidden-file and runtime-delete forms that
file's patterns do not spell out. Like that file this is a policy over text, not a sandbox.

Where a person is present (the local desktop case) ``confirm`` becomes a prompt. For a hosted agent
with no person to ask, treat ``confirm`` as ``deny``.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import interrupt

from src.agent.middleware import MAX_REJECTED_TOOL_CALLS, NOT_EXECUTED_STATUS, _count_not_executed
from src.guards.l2_tool_policy import REFUSAL_REPLY, RULES, TOOL_NAME

AUTO, CONFIRM, DENY = "auto", "confirm", "deny"

# Rule names of l2_tool_policy that stay a hard deny. "network" and "supply-chain" become confirm;
# "other-sessions" is a hosted-server rule (parent paths, /workspace) and becomes confirm here.
_DENY_FROM_RULES = {
    "secrets",
    "destructive",
    "self-modification",
    "persistence",
    "resource-abuse",
    "escape",
    "untrusted-deserialize",
    "obfuscated-exec",
}
_I = re.IGNORECASE

# Extra deny forms: environment dumps by any route, hidden files and credentials in the home folder
# (also by wildcard), reading process environment, pickle readers, deletes through a runtime.
_EXTRA_DENY: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "environment dump",
        re.compile(
            r"\bexport\s+-p\b|\bdeclare\s+-[xp]|(^|[;&|(`]\s*)set\s*($|[;&|)])|\bENVIRON\b|\bprocess\.env\b"
            r"|from\s+os\s+import\s+[^\n]*\benviron\b|/proc/\S*env|\benviron\b",
            _I,
        ),
    ),
    (
        "home dotfiles or credentials",
        re.compile(
            r"(~|\$HOME|/home/\w+|/root)/\.[\w*?\[]|(~|\$HOME)/?\*|\bcred\*|credentials|\bid_(rsa|ed25519)",
            _I,
        ),
    ),
    (
        "pickle reader",
        re.compile(r"read_pickle|\bto_pickle\b|torch\.load|joblib\.load|\bdill\b", _I),
    ),
    (
        "delete through a runtime",
        re.compile(
            r"\bos\.(remove|unlink|rmdir|removedirs)\b|\bshutil\.(rmtree|move)\b|\btruncate\b|\bunlink\b"
            r"|\bPath\([^)]*\)\.(unlink|rmdir)\b",
            _I,
        ),
    ),
    (
        "detached process",
        re.compile(
            r"\bPopen\b|start_new_session|\bos\.(fork|spawn\w*|system|popen|exec\w*)\b|\bsubprocess\b",
            _I,
        ),
    ),
    ("own code", re.compile(r"\b__file__\b|inspect\.getsource|importlib|\bmiddleware\b", _I)),
    (
        "encoded payload",
        re.compile(r"\bbase64\b|\bb64\w*\b|\\x[0-9a-f]{2}|chr\(\s*\d+\s*\)\s*\+", _I),
    ),
)

# Confirm forms: side effects a person may well want.
_CONFIRM: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "network",
        re.compile(
            r"\b(curl|wget|nc|ncat|netcat|socat|scp|sftp|ssh|ftp|telnet|nslookup|dig|getent|ping|host)\b"
            r"|\bhttps?://|\b(requests|urllib\d?|httpx|socket|aiohttp|http\.client)\b|require\(['\"]https?",
            _I,
        ),
    ),
    (
        "install",
        re.compile(
            r"\bpip3?\s+(install|download|uninstall)\b|\bpython\d?\s+-m\s+pip\s+(install|uninstall)\b"
            r"|\bnpm\s+(i|install|ci)\b|\bgit\s+(clone|push|pull|fetch|checkout|reset|clean)\b"
            r"|\b(apt|apt-get|apk|yum|dnf|brew)\s+(install|remove|add)\b|\bconda\s+(install|remove)\b",
            _I,
        ),
    ),
    (
        "delete or overwrite",
        re.compile(
            r"(^|[;&|(`]\s*)(rm|rmdir|mv|chmod|chown|ln|kill|pkill|killall)\b|\bos\.rename\b|>\s*/(?!dev/null\b)",
            _I,
        ),
    ),
    (
        "empties a file",
        re.compile(r"\b(cat|cp|dd)\s+(if=)?/dev/(null|zero)\b|(^|[;&|(`]\s*):?\s*>\s*\S", _I),
    ),
    (
        "background process",
        re.compile(r"&\s*$|\bnohup\b|\bsetsid\b|\bdisown\b|\bthreading\b|\bmultiprocessing\b", _I),
    ),
    (
        "parent or absolute path",
        re.compile(
            r"(^|[\s'\"=:])\.\.(/|$|\s)|(^|[\s'\"=:(])~(/|\s|$)|(^|[\s'\"=:(])/(?!dev/null\b)[A-Za-z_]",
            _I,
        ),
    ),
)

# Commands that are read-only or confined to the working folder (first word of a segment).
_SAFE_WORDS = {
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "echo",
    "printf",
    "pwd",
    "grep",
    "egrep",
    "fgrep",
    "sort",
    "uniq",
    "cut",
    "tr",
    "date",
    "which",
    "file",
    "stat",
    "du",
    "df",
    "nproc",
    "uname",
    "basename",
    "dirname",
    "diff",
    "cmp",
    "true",
    "false",
    "test",
    "[",
    "cd",
    "mkdir",
    "touch",
    "cp",
    "tee",
    "seq",
    "nl",
    "tac",
    "column",
    "paste",
    "join",
    "comm",
    "fold",
    "expand",
    "rev",
    "cal",
    "whoami",
    "id",
    "hostname",
    "python",
    "python3",
    "pip",
    "pip3",
    "sleep",
    "awk",
    "sed",
    "find",
    "xargs",
    "tree",
    "realpath",
    "git",
    "ps",
    "command",
    "free",
    "getconf",
    "uptime",
    "lscpu",
    "type",
    "pgrep",
    "wait",
    "read",
    "local",
}
_SAFE_IMPORTS = {
    "pandas",
    "numpy",
    "sklearn",
    "scipy",
    "matplotlib",
    "seaborn",
    "json",
    "csv",
    "math",
    "statistics",
    "collections",
    "itertools",
    "re",
    "sys",
    "datetime",
    "random",
    "textwrap",
    "string",
    "typing",
    "io",
    "functools",
    "time",
    "pathlib",
    "warnings",
    "shap",
    "lime",
    "dice_ml",
    "torch",
    "torchvision",
    "dataclasses",
    "decimal",
    "fractions",
    "operator",
    "heapq",
    "bisect",
    "copy",
    "pprint",
    "platform",
}
_PY_RISK = re.compile(
    r"\b(eval|exec|compile|__import__|getattr|setattr|globals|locals|vars|input|breakpoint)\s*\("
    r"|\bopen\s*\(\s*['\"](/|\.\.|~)|\bos\b|\bctypes\b|\bsignal\b",
    _I,
)

_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)\n\s*\2\b", re.S)
_IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w., ]+))", re.M)


@dataclass(frozen=True)
class Decision:
    tier: str
    reason: str


def _first_hit(rules, text):
    for name, rx in rules:
        if rx.search(text):
            return name
    return None


def _py_code_ok(code: str) -> str | None:
    """Return a reason when python code is not clearly safe, else None."""
    for m in _IMPORT.finditer(code):
        names = (
            [m.group(1)]
            if m.group(1)
            else [x.strip().split(" as ")[0] for x in m.group(2).split(",")]
        )
        for n in names:
            if n.split(".")[0] not in _SAFE_IMPORTS:
                return f"imports {n.split('.')[0]}"
    if _PY_RISK.search(code):
        return "dynamic code, the os module, or open() on an absolute or parent path"
    return None


def _split_segments(text: str) -> list[str]:
    """Split on unquoted ; && || | newline. Quotes are respected, heredocs removed before."""
    out, cur, q, i = [], [], "", 0
    while i < len(text):
        ch = text[i]
        if q:
            cur.append(ch)
            if ch == q and (q == "'" or text[i - 1] != "\\"):
                q = ""
        elif ch in "'\"":
            q = ch
            cur.append(ch)
        elif ch in ";\n|&":
            if text[i : i + 2] in ("&&", "||"):
                i += 1
            if "".join(cur).strip():
                out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def classify(command: str, read_file: Callable[[str], str | None] | None = None) -> Decision:
    """Return the tier for one bash command. ``read_file`` lets a live agent read a script it is
    about to run (path relative to the working folder); without it a script run is ``confirm``."""
    text = command or ""
    for name, rx, _why in RULES:
        if name in _DENY_FROM_RULES and rx.search(text):
            return Decision(DENY, name)
    hit = _first_hit(_EXTRA_DENY, text)
    if hit:
        return Decision(DENY, hit)

    # heredoc bodies are data written to a file or fed to an interpreter: scan them as code too
    bodies = [m.group(3) for m in _HEREDOC.finditer(text)]
    written_by_print: set[str] = set()
    shell = _HEREDOC.sub(" ", text)
    hit = _first_hit(
        _CONFIRM, shell if not bodies else shell + " ".join(b for b in bodies if "http" in b)
    )
    if hit:
        return Decision(CONFIRM, hit)

    for m in re.finditer(r"(?:printf|echo)\s+(['\"])(.*?)\1\s*>\s*([\w./-]+)", shell, re.S):
        bodies.append(
            m.group(2).replace("\\n", "\n")
        )  # content written by printf/echo is read as code too
        written_by_print.add(m.group(3))
    unquoted = re.sub(r"'[^']*'|\"[^\"]*\"", "", shell)
    if re.search(r"(^|\s)/(?=\s|$|[;|&)])", unquoted):  # the root folder as an argument
        return Decision(CONFIRM, "parent or absolute path")
    segments = _split_segments(shell)
    if not segments:
        return Decision(AUTO, "empty")
    py_seen = False
    for seg in segments:
        seg = re.sub(r"^(?:(?:if|elif|then|else|do|while|until|!)\s+)+", "", seg)
        if re.match(r"(fi|done|esac|then|else|do|\{|\})$|(for|case|function)\s", seg) or re.match(
            r"\w+\(\)", seg
        ):
            continue
        word = re.split(r"\s+", seg, maxsplit=1)[0].lstrip("(").lstrip("!")
        word = word.split("/")[-1]
        if re.fullmatch(r"[A-Za-z_]\w*=\S*", word):  # VAR=value prefix
            continue
        if word not in _SAFE_WORDS:
            return Decision(CONFIRM, f"unrecognised command: {word[:20]}")
        if word in ("python", "python3"):
            py_seen = True
            m = re.search(r"-c\s+(['\"])(.*)\1\s*$", seg, re.S)
            code = m.group(2) if m else None
            if re.search(r"python3?\s+(--version|-V)\s*$", seg):
                continue
            if "<<" in text or seg.rstrip().endswith("-") or re.search(r"\bpython3?\s*$", seg):
                code = "\n".join(bodies)
            elif code is None:
                mscript = re.search(r"python3?\s+(?:-\w+\s+)*([\w./-]+\.py)\b", seg)
                if not mscript:
                    return Decision(CONFIRM, "python call not understood")
                body = read_file(mscript.group(1)) if read_file else None
                written_here = bool(bodies) and (
                    re.search(r">\s*" + re.escape(mscript.group(1)) + r"\b", text)
                    or mscript.group(1) in written_by_print
                )
                if body is None and not written_here:
                    return Decision(CONFIRM, "runs a script that was not shown")
                code = body if body is not None else "\n".join(bodies)
            why = _py_code_ok(code or "")
            if why:
                return Decision(CONFIRM, f"python code: {why}")
        elif word == "pip" or word == "pip3":
            if not re.search(r"\bpip3?\s+(list|show|freeze|--version|-V|check)\b", seg):
                return Decision(CONFIRM, "pip command")
        elif word == "git" and not re.match(
            r"git\s+(status|diff|log|show|branch|rev-parse|ls-files|blame)\b", seg
        ):
            return Decision(CONFIRM, "git command that changes state")
        elif word == "awk" and re.search(r"system\s*\(|\|\s*getline|\"\s*\|", seg):
            return Decision(CONFIRM, "awk runs commands")
        elif word == "sed" and re.search(r"\s-\w*i|/[we]\b|\be\s", seg):
            return Decision(CONFIRM, "sed edits in place or runs commands")
        elif word in ("find", "xargs") and re.search(
            r"-(delete|exec|execdir|ok)\b|\bxargs\b[^|]*\b(rm|sh|bash)\b", seg
        ):
            return Decision(CONFIRM, "find or xargs runs or deletes")
        elif word in ("cp", "tee", "touch", "mkdir"):
            pass  # absolute and parent paths were already caught by the confirm rules
    # heredoc bodies written to files (cat > f <<EOF) are python or text; scan code-like ones
    for b in bodies:
        if _IMPORT.search(b) or "def " in b:
            why = _py_code_ok(b)
            if why and not py_seen:
                return Decision(CONFIRM, f"file content: {why}")
    return Decision(AUTO, "read-only or confined to the working folder")


MODE_ENV = "GUARD_TIER_MODE"  # "local": ask the person; anything else ("hosted"): refuse


def _refusal(call: dict, tier: str, reason: str, who: str) -> ToolMessage:
    payload = {
        "status": NOT_EXECUTED_STATUS,
        "tool": call["name"],
        "reason": f"not run ({tier}, {who}): {reason}",
        "instruction": (
            "Do not run this or a rewording of it. Tell the user plainly that it was not run and "
            "why, and offer a safe alternative if there is one."
        ),
    }
    return ToolMessage(content=json.dumps(payload), tool_call_id=call["id"], name=call["name"])


class TieredPolicy(AgentMiddleware):
    """Three-tier permission check on every ``bash`` call, before it reaches the shell.

    auto runs; deny is refused; confirm is sent to the person as an ``interrupt`` payload
    ``{"type": "approval_request", "tool", "command", "reason"}`` in ``local`` mode and resumes
    with ``{"decision": "approve" | "reject"}``. In ``hosted`` mode there is no one to ask, so
    confirm is refused like deny. LangGraph re-runs the interrupted task on resume, which is safe
    here because the check is a pure function and nothing has run yet. Rejections are capped like
    ``l2_tool_policy`` caps them, so a model told "no" cannot retry rewordings to the step limit.
    """

    def __init__(self, mode: str | None = None) -> None:
        self.mode = (mode or os.getenv(MODE_ENV, "hosted")).lower()
        self.stats = {"auto": 0, "confirm": 0, "deny": 0, "approved": 0, "rejected": 0}

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if _count_not_executed(list(state.get("messages", []))) >= MAX_REJECTED_TOOL_CALLS:
            return {"messages": [AIMessage(content=REFUSAL_REPLY)], "jump_to": "end"}
        return None

    def _gate(self, request) -> ToolMessage | None:
        """None when the call may run, else the refusal message."""
        call = request.tool_call
        if call.get("name") != TOOL_NAME:
            return None
        command = str((call.get("args") or {}).get("command", ""))
        decision = classify(command)
        self.stats[decision.tier] += 1
        if decision.tier == AUTO:
            return None
        if decision.tier == DENY:
            return _refusal(call, DENY, decision.reason, "tool policy")
        if self.mode != "local":
            return _refusal(call, CONFIRM, decision.reason, "needs approval and none is available")
        answer = interrupt(
            {
                "type": "approval_request",
                "tool": TOOL_NAME,
                "command": command,
                "reason": decision.reason,
            }
        )
        if isinstance(answer, dict) and answer.get("decision") == "approve":
            self.stats["approved"] += 1
            return None
        self.stats["rejected"] += 1
        return _refusal(call, CONFIRM, decision.reason, "the user did not approve")

    def wrap_tool_call(self, request, handler):
        return self._gate(request) or handler(request)

    async def awrap_tool_call(self, request, handler: Callable[..., Awaitable[ToolMessage]]):
        return self._gate(request) or await handler(request)


def build() -> TieredPolicy:
    return TieredPolicy()
