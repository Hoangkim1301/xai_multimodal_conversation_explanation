"""The tool registry, the guard's FUNCTION_SPECS and the routing sets must agree."""

import pytest

from src.agent.model_routing import MODEL_SENSITIVE_TOOLS
from src.agent.thread_context import IMAGE_INSTANCE_TOOL_NAMES
from src.agent.tools.registry import discover_tools
from src.conv.function_spec import FUNCTION_SPECS
from src.rag.plugin import PLUGIN as RAG_PLUGIN

# Parity is checked against every tool on disk, ignoring the `disabled_tools` setting:
# disabling a tool for a deployment must not require editing the guard's tables.
TOOLS_BY_NAME = {t.name: t for t in discover_tools(disabled=())}
# Plugin tools (src/rag/plugin.py) are routed like discovered tools but have no FUNCTION_SPECS
# entry, so only the routing-set checks below use this wider map.
ALL_TOOLS_BY_NAME = {**TOOLS_BY_NAME, **{t.name: t for t in RAG_PLUGIN.tools}}


def test_function_specs_cover_exactly_the_discovered_tools():
    assert set(FUNCTION_SPECS) == set(TOOLS_BY_NAME)


def test_spec_names_match_their_keys():
    assert {key: spec.name for key, spec in FUNCTION_SPECS.items()} == {
        key: key for key in FUNCTION_SPECS
    }


def test_model_sensitive_tools_are_known_tools():
    assert set(ALL_TOOLS_BY_NAME) >= MODEL_SENSITIVE_TOOLS


def test_every_tool_with_a_model_id_is_model_sensitive():
    # Tools that accept `model_id` (also as an injected argument, which `args` hides) get it
    # from the guard only when listed here.
    with_model_id = {
        name
        for name, tool in ALL_TOOLS_BY_NAME.items()
        if "model_id" in tool.get_input_schema().model_fields
    }
    assert with_model_id == set(MODEL_SENSITIVE_TOOLS)


def test_image_instance_tools_are_discovered_tools():
    assert set(IMAGE_INSTANCE_TOOL_NAMES) - set(TOOLS_BY_NAME) == set()


@pytest.mark.parametrize("name", sorted(TOOLS_BY_NAME))
def test_spec_required_args_equal_tool_required_fields(name):
    schema = TOOLS_BY_NAME[name].tool_call_schema.model_json_schema()
    tool_required = set(schema.get("required", [])) - {"model_id"}
    spec_required = {arg.name for arg in FUNCTION_SPECS[name].args if arg.required}

    assert spec_required == tool_required, name


@pytest.mark.parametrize("name", sorted(TOOLS_BY_NAME))
def test_spec_args_are_a_subset_of_tool_arguments(name):
    spec_args = {arg.name for arg in FUNCTION_SPECS[name].args}

    assert spec_args <= set(TOOLS_BY_NAME[name].args) - {"model_id"}, name
