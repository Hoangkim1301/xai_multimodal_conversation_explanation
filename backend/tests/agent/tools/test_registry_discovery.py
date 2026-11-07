"""Tests for convention-based tool discovery (no manifests)."""

import itertools
import textwrap
from pathlib import Path

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from src.agent.tools import registry
from src.agent.tools.registry import TOOLS, discover_tools, parse_tool_names
from src.config.settings import settings

EXPECTED_TOOL_NAMES = {
    "explain_how_to_be_that",
    "explain_how_to_still_be_this",
    "explain_why_not",
    "get_data_information",
    "get_global_explanation",
    "get_llm_opinion",
    "get_local_explanation",
    "get_model_information",
    "get_model_performance",
    "get_output_information",
    "get_prediction",
}

_package_counter = itertools.count()


def _tool_source(*names: str) -> str:
    blocks = [
        f'''
        @tool
        def {name}() -> str:
            """Return {name}."""
            return "{name}"
        '''
        for name in names
    ]
    return "from langchain_core.tools import tool\n" + textwrap.dedent("\n".join(blocks))


@pytest.fixture
def make_package(tmp_path: Path, monkeypatch):
    """Create a throwaway tools package on sys.path and return a builder for its folders."""
    name = f"tmp_tools_pkg_{next(_package_counter)}"
    root = tmp_path / name
    root.mkdir()
    (root / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    def add(folder: str, source: str | None, filename: str = "tool.py") -> None:
        directory = root / folder
        directory.mkdir()
        if source is not None:
            (directory / filename).write_text(source, encoding="utf-8")

    add.package_name = name
    return add


# ---------------------------------------------------------------------------
# Real tool tree
# ---------------------------------------------------------------------------


def test_discovers_all_eleven_tools():
    tools = discover_tools(disabled=())

    assert {t.name for t in tools} == EXPECTED_TOOL_NAMES
    assert len(tools) == len(EXPECTED_TOOL_NAMES)


def test_discovery_order_is_sorted_and_deterministic():
    names = [t.name for t in discover_tools(disabled=())]

    assert names == sorted(names)
    assert names == [t.name for t in discover_tools(disabled=())]


def test_module_level_tools_match_discovery():
    assert {t.name for t in TOOLS} == EXPECTED_TOOL_NAMES - parse_tool_names(
        settings.disabled_tools
    )


def test_tools_are_importable_from_their_tool_module():
    from src.agent.tools.prediction.tool import get_prediction

    assert get_prediction.name == "get_prediction"


def test_no_manifest_files_remain():
    tools_dir = Path(registry.__file__).parent

    assert list(tools_dir.glob("*/manifest.json")) == []
    assert not (tools_dir / "manifests.py").exists()


def test_disabled_argument_filters_tools():
    tools = discover_tools(disabled={"get_prediction", "get_llm_opinion"})

    assert {t.name for t in tools} == EXPECTED_TOOL_NAMES - {"get_prediction", "get_llm_opinion"}


def test_disabled_tools_setting_is_read_by_default(monkeypatch):
    monkeypatch.setattr(settings, "disabled_tools", " get_prediction , explain_why_not,,")

    names = {t.name for t in discover_tools()}

    assert names == EXPECTED_TOOL_NAMES - {"get_prediction", "explain_why_not"}


def test_unknown_disabled_name_is_ignored_with_a_warning(caplog):
    with caplog.at_level("WARNING", logger=registry.logger.name):
        tools = discover_tools(disabled={"no_such_tool"})

    assert {t.name for t in tools} == EXPECTED_TOOL_NAMES
    assert "no_such_tool" in caplog.text


def test_parse_tool_names():
    assert parse_tool_names("") == set()
    assert parse_tool_names(None) == set()
    assert parse_tool_names("a, b ,,c") == {"a", "b", "c"}
    assert parse_tool_names(["a", " b "]) == {"a", "b"}


# ---------------------------------------------------------------------------
# Discovery rules on a temporary package
# ---------------------------------------------------------------------------


def test_discovers_tools_in_any_folder_with_a_tool_module(make_package):
    make_package("beta", _tool_source("beta_tool"))
    make_package("alpha", _tool_source("alpha_tool"))

    tools = discover_tools(make_package.package_name, disabled=())

    assert [t.name for t in tools] == ["alpha_tool", "beta_tool"]


def test_one_module_can_define_several_tools(make_package):
    make_package("many", _tool_source("one_tool", "two_tool"))

    tools = discover_tools(make_package.package_name, disabled=())

    assert [t.name for t in tools] == ["one_tool", "two_tool"]


def test_duplicate_tool_names_raise(make_package):
    make_package("first", _tool_source("same_name"))
    make_package("second", _tool_source("same_name"))

    with pytest.raises(ValueError, match="Duplicate tool name 'same_name'"):
        discover_tools(make_package.package_name, disabled=())


def test_duplicate_names_raise_even_when_disabled(make_package):
    make_package("first", _tool_source("same_name"))
    make_package("second", _tool_source("same_name"))

    with pytest.raises(ValueError):
        discover_tools(make_package.package_name, disabled={"same_name"})


def test_the_same_tool_object_imported_twice_is_not_a_duplicate(make_package):
    make_package("origin", _tool_source("shared_tool"))
    make_package(
        "reexport",
        f"from {make_package.package_name}.origin.tool import shared_tool\n",
    )

    tools = discover_tools(make_package.package_name, disabled=())

    assert [t.name for t in tools] == ["shared_tool"]


def test_underscore_folders_are_skipped(make_package):
    make_package("_hidden", "raise RuntimeError('must not be imported')")
    make_package("visible", _tool_source("visible_tool"))

    tools = discover_tools(make_package.package_name, disabled=())

    assert [t.name for t in tools] == ["visible_tool"]


def test_folders_without_tool_module_are_skipped(make_package):
    make_package("helpers", "raise RuntimeError('must not be imported')", filename="util.py")
    make_package("empty", None)
    make_package("real", _tool_source("real_tool"))

    tools = discover_tools(make_package.package_name, disabled=())

    assert [t.name for t in tools] == ["real_tool"]


def test_non_tool_module_attributes_are_ignored(make_package):
    make_package(
        "mixed",
        _tool_source("mixed_tool") + "\nNOT_A_TOOL = 3\n\ndef helper():\n    return 1\n",
    )

    tools = discover_tools(make_package.package_name, disabled=())

    assert [t.name for t in tools] == ["mixed_tool"]


def test_import_errors_propagate(make_package):
    make_package("broken", "import module_that_does_not_exist_anywhere\n")
    make_package("fine", _tool_source("fine_tool"))

    with pytest.raises(ImportError):
        discover_tools(make_package.package_name, disabled=())


def test_syntax_errors_propagate(make_package):
    make_package("broken", "def oops(:\n")

    with pytest.raises(SyntaxError):
        discover_tools(make_package.package_name, disabled=())


# ---------------------------------------------------------------------------
# Description seam
# ---------------------------------------------------------------------------


def test_default_description_hook_keeps_the_docstring(make_package):
    make_package("one", _tool_source("one_tool"))

    (tool,) = discover_tools(make_package.package_name, disabled=())

    assert tool.description == "Return one_tool."
    assert registry.apply_description(tool) is tool


def test_description_override_reaches_what_bind_tools_sends(make_package, monkeypatch):
    make_package("one", _tool_source("one_tool"))
    monkeypatch.setattr(
        registry,
        "apply_description",
        lambda t: t.model_copy(update={"description": "Managed prompt text."}),
    )

    (tool,) = discover_tools(make_package.package_name, disabled=())

    assert tool.description == "Managed prompt text."
    assert tool.tool_call_schema.model_json_schema()["description"] == "Managed prompt text."
    assert convert_to_openai_tool(tool)["function"]["description"] == "Managed prompt text."
    assert tool.invoke({}) == "one_tool"
