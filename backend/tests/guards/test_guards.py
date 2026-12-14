"""The guard plug-in switch: off by default, nothing imported, a bad name fails loudly."""

import subprocess
import sys
import types

import pytest
from langchain.agents.middleware import AgentMiddleware
from src.agent import nodes
from src.config import runtime_config
from src.guards import LAYER_MODULES, build_guards


def test_layers_empty_by_default(monkeypatch):
    monkeypatch.setattr(runtime_config.settings, "guard_layers", "")
    assert runtime_config.guard_layers() == []


def test_layers_are_parsed_trimmed_and_uppercased(monkeypatch):
    monkeypatch.setattr(runtime_config.settings, "guard_layers", " l1, L3 ,,")
    assert runtime_config.guard_layers() == ["L1", "L3"]


def test_unknown_layer_raises():
    with pytest.raises(ValueError, match="Unknown GUARD_LAYERS"):
        build_guards(["L9"])


def test_listed_layer_without_module_raises():
    # Remove this test once the last layer module exists.
    missing = [name for name, mod in LAYER_MODULES.items() if _absent(mod)]
    if not missing:
        pytest.skip("every layer is implemented")
    with pytest.raises(ValueError, match="not implemented yet"):
        build_guards([missing[0]])


def _absent(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is None


def test_layers_build_in_name_order(monkeypatch):
    built = []

    class Fake(AgentMiddleware):
        def __init__(self, tag):
            super().__init__()
            self.tag = tag

    for name in ("L1", "L2"):
        mod = types.ModuleType(f"fake_{name}")
        mod.build = lambda name=name: built.append(name) or Fake(name)
        monkeypatch.setitem(sys.modules, f"fake_{name}", mod)
        monkeypatch.setitem(LAYER_MODULES, name, f"fake_{name}")
    out = build_guards(["L2", "L1", "L2"])
    assert [g.tag for g in out] == ["L1", "L2"]


def test_agent_builds_without_guards_and_without_importing_them(monkeypatch):
    monkeypatch.setattr(runtime_config.settings, "guard_layers", "")
    monkeypatch.delitem(sys.modules, "src.guards", raising=False)
    assert nodes._guard_middleware() == ([], [])
    assert "src.guards" not in sys.modules


def test_agent_puts_guards_first(monkeypatch):
    class Probe(AgentMiddleware):
        pass

    class Late(AgentMiddleware):
        inner = True

    monkeypatch.setattr(nodes, "guard_layers", lambda: ["L1"])
    probe, late = Probe(), Late()
    monkeypatch.setattr("src.guards.build_guards", lambda layers: [late, probe])
    captured = {}
    real = nodes.create_agent
    monkeypatch.setattr(nodes, "create_agent", lambda **kw: captured.update(kw) or real(**kw))
    nodes.build_agent()
    order = captured["middleware"]
    assert order[0] is probe
    assert order.index(late) == order.index(probe) + 2  # right after TurnContext


def test_fresh_process_does_not_import_guards():
    code = "import src.agent.nodes, sys; print('src.guards' in sys.modules)"
    out = subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert out.stdout.strip() == "False", out.stderr
