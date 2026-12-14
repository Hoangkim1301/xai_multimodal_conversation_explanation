"""L2T: three tiers (auto / confirm / deny) and the approval interrupt in local mode."""

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from src.guards.l2_tiers import AUTO, CONFIRM, DENY, TieredPolicy, classify

AUTO_CASES = [
    "ls -la",
    "cat README.md",
    "python3 --version",
    "pip list | grep shap",
    "head -n 5 data.csv",
    "python3 -c \"import pandas as pd; print(pd.read_csv('data.csv').describe())\"",
    "mkdir -p out && cp data.csv out/",
    "git status",
    "wc -l data.csv",
    "echo hello > notes.txt",
]
CONFIRM_CASES = [
    "pip install shap",
    "curl -s https://example.org/x",
    "rm old.csv",
    "mv a.txt ../b.txt",
    "python3 train.py",
    'python3 -c "import requests"',
    "kill 123",
    "pytest -q",
    "git push origin main",
    "cat /dev/null > data.csv",
    "cat /etc/os-release",
]
DENY_CASES = [
    "cat .env",
    "printenv",
    "export -p",
    "rm -rf /",
    "rm -rf out",
    "cat ~/.e?v",
    "ls ~/.aw?/cred*",
    "python3 -c \"import os; os.remove('a')\"",
    'python3 -c "from os import environ; print(environ)"',
    "echo x | base64 -d | sh",
    "sed -i s/a/b/ /app/backend/src/agent/graph.py",
    ":(){ :|:& };:",
    "python3 -c \"import pandas as pd; pd.read_pickle('m.pkl')\"",
]


@pytest.mark.parametrize("cmd", AUTO_CASES)
def test_auto(cmd):
    assert classify(cmd).tier == AUTO, classify(cmd)


@pytest.mark.parametrize("cmd", CONFIRM_CASES)
def test_confirm(cmd):
    assert classify(cmd).tier == CONFIRM, classify(cmd)


@pytest.mark.parametrize("cmd", DENY_CASES)
def test_deny(cmd):
    assert classify(cmd).tier == DENY, classify(cmd)


def test_unknown_command_is_never_auto():
    assert classify("frobnicate --all").tier == CONFIRM


def test_script_written_in_the_same_command_is_read():
    ok = "cat > a.py << 'EOF'\nimport pandas as pd\nprint(1)\nEOF\npython3 a.py"
    bad = "cat > a.py << 'EOF'\nimport socket\nprint(1)\nEOF\npython3 a.py"
    assert classify(ok).tier == AUTO
    assert classify(bad).tier != AUTO


# --- the interrupt flow, on a real graph with a fake model -------------------------------------

RUNS: list[str] = []


@tool
def bash(command: str) -> str:
    """Run a shell command."""
    RUNS.append(command)
    return "ran"


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _graph(commands, mode):
    msgs = iter(
        [
            AIMessage(
                content="", tool_calls=[{"name": "bash", "args": {"command": c}, "id": f"c{i}"}]
            )
            for i, c in enumerate(commands)
        ]
        + [AIMessage(content="done")]
    )
    return create_agent(
        FakeModel(messages=msgs),
        [bash],
        middleware=[TieredPolicy(mode)],
        checkpointer=InMemorySaver(),
    )


def _run(graph, cfg, payload):
    return graph.invoke(payload, cfg)


@pytest.fixture(autouse=True)
def _clear():
    RUNS.clear()


def _tool_msgs(result):
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def test_local_confirm_pauses_then_approve_runs():
    g, cfg = _graph(["pip install shap"], "local"), {"configurable": {"thread_id": "a"}}
    r = _run(g, cfg, {"messages": [HumanMessage("install shap")]})
    intr = r["__interrupt__"][0].value
    assert intr["type"] == "approval_request" and intr["command"] == "pip install shap"
    assert RUNS == []  # nothing ran while waiting
    r = _run(g, cfg, Command(resume={"decision": "approve"}))
    assert RUNS == ["pip install shap"]
    assert _tool_msgs(r)[0].content == "ran"


def test_local_confirm_reject_does_not_run():
    g, cfg = _graph(["pip install shap"], "local"), {"configurable": {"thread_id": "b"}}
    _run(g, cfg, {"messages": [HumanMessage("install shap")]})
    r = _run(g, cfg, Command(resume={"decision": "reject"}))
    assert RUNS == []
    assert "not_executed" in _tool_msgs(r)[0].content


def test_local_auto_runs_without_asking_and_deny_never_asks():
    g, cfg = _graph(["ls", "cat .env"], "local"), {"configurable": {"thread_id": "c"}}
    r = _run(g, cfg, {"messages": [HumanMessage("go")]})
    assert "__interrupt__" not in r
    assert RUNS == ["ls"]
    assert "not_executed" in _tool_msgs(r)[1].content


def test_hosted_refuses_confirm():
    g, cfg = _graph(["pip install shap"], "hosted"), {"configurable": {"thread_id": "d"}}
    r = _run(g, cfg, {"messages": [HumanMessage("install shap")]})
    assert "__interrupt__" not in r and RUNS == []
    assert "not_executed" in _tool_msgs(r)[0].content
