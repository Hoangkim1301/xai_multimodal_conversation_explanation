"""Plugin contract: an off plugin loads nothing; an on plugin supplies its parts."""

import itertools
import sys
import textwrap

import pytest

from src.agent.plugins import load_plugins

_counter = itertools.count()


@pytest.fixture
def plugin_pkg(tmp_path, monkeypatch):
    """Write a throwaway top-level package ``fakeplug<N>`` and return a writer for it."""
    name = f"fakeplug{next(_counter)}"
    root = tmp_path / name
    root.mkdir()
    (root / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))

    def write(source: str) -> str:
        (root / "plugin.py").write_text(textwrap.dedent(source))
        return name

    yield write
    for module in [m for m in sys.modules if m == name or m.startswith(f"{name}.")]:
        del sys.modules[module]


_ON_SOURCE = '''
    from langchain_core.tools import tool
    from src.agent.plugins import Plugin

    CHECKS = []

    @tool
    def fake_search() -> str:
        """Search fake documents."""
        return "x"

    PLUGIN = Plugin(
        name="fake",
        tools=[fake_search],
        skill="Use fake_search for fake documents.",
        startup_check=lambda: CHECKS.append("ran"),
    )
'''


def test_off_plugin_is_never_imported(plugin_pkg):
    name = plugin_pkg("raise RuntimeError('imported although off')")
    loaded = load_plugins({"fake": (f"{name}.plugin", False)})
    assert loaded == []
    assert f"{name}.plugin" not in sys.modules


def test_on_plugin_supplies_tools_skill_and_runs_startup_check(plugin_pkg):
    name = plugin_pkg(_ON_SOURCE)
    [plugin] = load_plugins({"fake": (f"{name}.plugin", True)})
    assert [t.name for t in plugin.tools] == ["fake_search"]
    assert plugin.skill.startswith("Use fake_search")
    assert sys.modules[f"{name}.plugin"].CHECKS == ["ran"]


def test_on_plugin_with_missing_module_fails_loudly():
    with pytest.raises(ModuleNotFoundError):
        load_plugins({"ghost": ("no_such_pkg_xyz.plugin", True)})


def test_plugin_without_optional_parts_is_valid(plugin_pkg):
    name = plugin_pkg("from src.agent.plugins import Plugin\nPLUGIN = Plugin(name='bare')\n")
    [plugin] = load_plugins({"bare": (f"{name}.plugin", True)})
    assert plugin.tools == [] and plugin.skill == "" and plugin.routes is None


def test_unavailable_plugin_is_skipped_and_contributes_nothing(plugin_pkg):
    name = plugin_pkg(
        """
        from src.agent.plugins import Plugin, PluginUnavailable

        def _down():
            raise PluginUnavailable("no database")

        PLUGIN = Plugin(name="down", startup_check=_down)
        """
    )

    assert load_plugins({"down": (f"{name}.plugin", True)}) == []


def test_other_startup_errors_still_propagate(plugin_pkg):
    name = plugin_pkg(
        """
        from src.agent.plugins import Plugin

        def _broken():
            raise RuntimeError("bug")

        PLUGIN = Plugin(name="broken", startup_check=_broken)
        """
    )

    with pytest.raises(RuntimeError, match="bug"):
        load_plugins({"broken": (f"{name}.plugin", True)})
