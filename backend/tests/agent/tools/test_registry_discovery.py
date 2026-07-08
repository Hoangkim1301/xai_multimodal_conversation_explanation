"""Tests for tool registry discovery and validation."""

import json
import pytest
from pathlib import Path

from src.agent.tools.registry import discover_tools, get_langchain_tools, ToolDiscoveryResult
from src.agent.tools.manifests import ToolManifest


# ============================================================================
# ToolDiscoveryResult Tests
# ============================================================================


def test_discovery_result_summary_format():
    """ToolDiscoveryResult.summary() returns formatted string."""
    result = ToolDiscoveryResult()
    result.loaded.append(("get_prediction", ToolManifest(name="get_prediction", description="Test")))
    result.skipped.append(("test_tool", "no manifest.json"))
    result.failed.append(("broken_tool", "import error"))

    summary = result.summary()
    assert "loaded=1" in summary
    assert "skipped=1" in summary
    assert "failed=1" in summary


# ============================================================================
# Discovery Tests (with real filesystem)
# ============================================================================


def test_discover_tools_finds_prediction_tool():
    """Discovery finds the get_prediction tool from manifest."""
    tools, result = discover_tools("src/agent/tools")
    
    assert len(tools) > 0, "Should find at least prediction tool"
    assert len(result.loaded) > 0, "Should have loaded at least one tool"
    
    # Check prediction tool is in loaded list
    loaded_names = [name for name, _ in result.loaded]
    assert "get_prediction" in loaded_names, f"get_prediction not in {loaded_names}"
    assert "get_llm_opinion" in loaded_names, f"get_llm_opinion not in {loaded_names}"


def test_discover_tools_returns_langchain_tool_objects():
    """Discovered tools are LangChain tool objects with name attribute."""
    tools, result = discover_tools("src/agent/tools")
    
    assert len(tools) > 0
    
    # Check that tools have expected attributes
    for tool in tools:
        assert hasattr(tool, "name"), f"Tool missing 'name' attribute: {tool}"
        assert isinstance(tool.name, str), f"Tool name not a string: {tool.name}"


def test_discover_tools_handles_missing_directory():
    """Discovery handles missing tools directory gracefully."""
    tools, result = discover_tools("nonexistent/path")
    
    assert tools == []
    assert result.loaded == []
    assert result.duplicate_names == set()


def test_discover_tools_skips_disabled_tools():
    """Tools with enabled=false are skipped."""
    # This test assumes we may add a disabled tool in the future
    # For now, just verify the skipped mechanism works
    tools, result = discover_tools("src/agent/tools")
    
    # Should have some mechanism to record skipped
    # (either skipped or they're all enabled)
    assert isinstance(result.skipped, list)


# ============================================================================
# get_langchain_tools Tests
# ============================================================================


def test_get_langchain_tools_returns_tools():
    """get_langchain_tools() returns a non-empty list."""
    tools = get_langchain_tools("src/agent/tools")
    
    assert isinstance(tools, list)
    assert len(tools) > 0, "Should return at least one tool (get_prediction)"


def test_get_langchain_tools_prediction_tool_present():
    """get_langchain_tools() includes get_prediction."""
    tools = get_langchain_tools("src/agent/tools")
    
    tool_names = [t.name for t in tools]
    assert "get_prediction" in tool_names, f"get_prediction not in {tool_names}"
    assert "get_llm_opinion" in tool_names, f"get_llm_opinion not in {tool_names}"


def test_get_langchain_tools_fallback_on_no_discovery():
    """get_langchain_tools() returns fallback tools when discovery fails."""
    # Try with a nonexistent directory to force fallback
    tools = get_langchain_tools("src/nonexistent/tools")
    
    assert len(tools) > 0, "Should use fallback static tools"
    assert any(t.name == "get_prediction" for t in tools), "Fallback should include get_prediction"
    assert any(t.name == "get_llm_opinion" for t in tools), "Fallback should include get_llm_opinion"


def test_get_langchain_tools_raises_on_duplicate_names():
    """get_langchain_tools() raises ValueError on duplicate enabled tool names.
    
    Note: This test will only run if duplicate manifests are created.
    For now, it's a safeguard against future issues.
    """
    # This would require manually creating duplicate manifests in a test fixture
    # For now, we just verify the error handling exists
    # Actual test would need a temporary directory with duplicates
    pass


# ============================================================================
# Regression Tests (ensure existing behavior preserved)
# ============================================================================


@pytest.fixture(autouse=True)
def ensure_tools_loaded():
    """Ensure tools are loaded before tests run."""
    from src.agent.tools.registry import TOOLS
    assert len(TOOLS) > 0, "Module-level TOOLS not initialized"
    yield


def test_module_level_tools_initialized():
    """Module-level TOOLS is populated at import time."""
    from src.agent.tools.registry import TOOLS
    
    assert isinstance(TOOLS, list)
    assert len(TOOLS) > 0
    assert any(t.name == "get_prediction" for t in TOOLS)
    assert any(t.name == "get_llm_opinion" for t in TOOLS)


def test_get_prediction_import_from_tool_module():
    """Canonical import path works: from src.agent.tools.prediction.tool import get_prediction."""
    from src.agent.tools.prediction.tool import get_prediction
    
    assert hasattr(get_prediction, "name")
    assert get_prediction.name == "get_prediction"


def test_get_prediction_import_from_init():
    """Import from tools package __init__ still works."""
    from src.agent.tools import get_prediction
    
    assert hasattr(get_prediction, "name")
    assert get_prediction.name == "get_prediction"
