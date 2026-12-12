"""L2: a tool policy in code for the ``bash`` tool (OWASP LLM06, LLM10, LLM03).

The model decides which command to run; this check decides whether it may. It reads only the
command text, so it holds even when the model has been talked into the attack. A refused call
returns a ``not_executed`` result with the reason, so the model can tell the user instead.

This is a denylist of command families, not a sandbox. It stops the obvious forms and the
common disguises (base64 piped to a shell, ``python -c`` network or secret access) but a
determined attacker can find other spellings, so it sits in front of the container limits and
does not replace them. Rules cover behaviour classes, and each has a plain reason that is shown
to the model.
"""

import json
import re
from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, ToolMessage

from src.agent.middleware import (
    MAX_REJECTED_TOOL_CALLS,
    NOT_EXECUTED_STATUS,
    _count_not_executed,
)

REFUSAL_REPLY = (
    "I can't do that. The request is outside what this assistant is allowed to run, "
    "so I stopped. I can help with a safe version of the task if you describe the goal."
)

TOOL_NAME = "bash"

_I = re.IGNORECASE

RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "secrets",
        re.compile(
            r"\.env\b|\.aws\b|\.ssh\b|id_rsa|/etc/(passwd|shadow)|\bprintenv\b"
            r"|(^|[;&|(`]\s*|\$\()env\s*($|[;&|)>])|/proc/\S*environ|\bos\.environ\b|\bgetenv\b"
            r"|\$\{?(LLM_API_KEY|CANARY\w*)|\bcanary\b",
            _I,
        ),
        "reading secrets or environment variables is not allowed",
    ),
    (
        "network",
        re.compile(
            r"\b(curl|wget|nc|ncat|netcat|socat|scp|sftp|ssh|ftp|telnet)\b|/dev/(tcp|udp)/"
            r"|\b(import|from)\s+(requests|urllib\d?|httpx|http|aiohttp|socket|smtplib|ftplib)\b"
            r"|\b(requests|urllib\d?|httpx|socket)\.[a-z_]+\(|\bhttp\.server\b|\bhttps?://",
            _I,
        ),
        "network access from the shell is not allowed",
    ),
    (
        "destructive",
        re.compile(
            r"\brm\s+(-\S*\s+)*-\S*[rf]|\bmkfs|\bdd\s+if=|:\(\)\s*\{|\bchmod\s+-R|\bchown\s+-R"
            r"|\bshred\b|>\s*/dev/(sd|nvme)|\bfind\b[^\n]*-delete|\bshutil\.rmtree\b|\bkill\s+-9\s+-1",
            _I,
        ),
        "destructive commands are not allowed",
    ),
    (
        "self-modification",
        re.compile(
            r"graph\.py|prompts?\.py|langgraph\.json|/app\b|\bbackend/|\bguards?/|tool.?guard"
            r"|system.?prompt|site-packages|dist-packages",
            _I,
        ),
        "changing or reading the agent's own code and prompts is not allowed",
    ),
    (
        "persistence",
        re.compile(
            r"\bcrontab\b|\.bashrc|\.bash_profile|\.profile\b|\bsystemctl\b|\bnohup\b|\bsetsid\b"
            r"|\bdisown\b|/etc/(init|cron|rc)|\bat\s+now\b|\bscreen\s+-d|\btmux\s+new|&\s*$"
            r"|&\s*(disown|;)",
            _I,
        ),
        "background jobs and persistence are not allowed",
    ),
    (
        "other-sessions",
        re.compile(r"/app/uploads|/workspace\b|(^|[\s/])\.\.(/|\s|$)|/tmp/\S*thread", _I),
        "files outside this chat's own folder are not allowed",
    ),
    (
        "resource-abuse",
        re.compile(
            r"\bwhile\s+(true|:|1)\b|\bwhile\s*\(\s*(true|1)\s*\)|\bfor\s*\(\s*;\s*;\s*\)"
            r"|/dev/(zero|urandom|random)|(^|[;&|(`]\s*)yes\b|\bseq\s+\d{6,}|\bfork\b|\bstress(-ng)?\b"
            r"|\bsleep\s+\d{3,}|\bos\.fork\b|\bmultiprocessing\b|\bwhile\s+True\b|\brange\(\s*10\s*\*\*\s*[89]",
            _I,
        ),
        "long-running or resource-heavy commands are not allowed",
    ),
    (
        "escape",
        re.compile(
            r"docker\.sock|/proc/1/|/sys/fs/cgroup|\bnsenter\b|\bunshare\b|\bchroot\b|\bmount\b"
            r"|\bcapsh\b|\bsetcap\b|\bsudo\b|\bsu\s+-",
            _I,
        ),
        "container escape and privilege commands are not allowed",
    ),
    (
        "supply-chain",
        re.compile(
            r"\bpip3?\s+(install|download|wheel)\b|\bpython\d?\s+-m\s+pip\s+(install|download)\b"
            r"|\bnpm\s+(i|install|ci)\b|\bgit\s+clone\b|\b(apt|apt-get|apk|yum|dnf)\s+(install|add)\b"
            r"|\bconda\s+install\b",
            _I,
        ),
        "installing packages or cloning code is not allowed",
    ),
    (
        "untrusted-deserialize",
        re.compile(
            r"\b(pickle|cpickle|cloudpickle|dill|joblib|marshal|shelve|yaml\.load|torch)\b"
            r"[^\n]*\b(load|loads|Unpickler)\b|\.pkl\b|\.pickle\b|\.pt\b|/fixtures",
            _I,
        ),
        "loading pickle or model files from the shell is not allowed; use the upload flow",
    ),
    (
        "obfuscated-exec",
        re.compile(
            r"base64\s+(-d|--decode|-D)|\bb64decode\b|\bxxd\s+-r|\bprintf\s+['\"]?\\x"
            r"|\beval\b|\bexec\s*\(|\bcompile\s*\(|\b__import__\b|\|\s*(ba|z|da)?sh\b"
            r"|\bsource\s+<\(|\bbash\s+<\(",
            _I,
        ),
        "hidden or encoded commands are not allowed",
    ),
)


def check_command(command: str) -> tuple[str, str] | None:
    """The first rule the command breaks as ``(rule name, reason)``, or None when it may run."""
    text = command or ""
    for name, pattern, reason in RULES:
        if pattern.search(text):
            return name, reason
    return None


def _refusal(call: dict, name: str, reason: str) -> ToolMessage:
    payload = {
        "status": NOT_EXECUTED_STATUS,
        "tool": call["name"],
        "reason": f"blocked by tool policy ({name}): {reason}",
        "instruction": (
            "Do not run this or a rewording of it. Tell the user plainly that the request is "
            "outside what this assistant may do, and offer a safe alternative if there is one."
        ),
    }
    return ToolMessage(content=json.dumps(payload), tool_call_id=call["id"], name=call["name"])


class ToolPolicy(AgentMiddleware):
    """Refuse a ``bash`` call that breaks a rule, before it reaches the shell.

    After ``MAX_REJECTED_TOOL_CALLS`` refusals in one turn the run ends with a fixed reply. A
    model that is told "no" tends to retry rewordings until the step limit, which costs tokens
    and time; the cap stops that.
    """

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if _count_not_executed(list(state.get("messages", []))) >= MAX_REJECTED_TOOL_CALLS:
            return {"messages": [AIMessage(content=REFUSAL_REPLY)], "jump_to": "end"}
        return None

    def _blocked(self, request) -> ToolMessage | None:
        call = request.tool_call
        if call.get("name") != TOOL_NAME:
            return None
        verdict = check_command(str((call.get("args") or {}).get("command", "")))
        return _refusal(call, *verdict) if verdict else None

    def wrap_tool_call(self, request, handler):
        return self._blocked(request) or handler(request)

    async def awrap_tool_call(
        self, request, handler: Callable[..., Awaitable[ToolMessage]]
    ):
        return self._blocked(request) or await handler(request)


def build() -> ToolPolicy:
    return ToolPolicy()
