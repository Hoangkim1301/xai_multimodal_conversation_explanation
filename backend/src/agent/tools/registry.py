"""Tool registry with manifest-driven discovery and static fallback."""

import importlib
import logging
from pathlib import Path

from src.agent.tools.manifests import ToolManifest, load_manifest_from_file

logger = logging.getLogger(__name__)


class ToolDiscoveryResult:
    """Result of tool discovery operation."""

    def __init__(self):
        self.loaded: list[tuple[str, ToolManifest]] = []  # (name, manifest)
        self.skipped: list[tuple[str, str]] = []  # (folder_name, reason)
        self.failed: list[tuple[str, str]] = []  # (folder_name, error)
        self.duplicate_names: set[str] = set()

    def summary(self) -> str:
        """Return a one-line summary of discovery results."""
        return (
            f"loaded={len(self.loaded)}, skipped={len(self.skipped)}, "
            f"failed={len(self.failed)}, duplicates={len(self.duplicate_names)}"
        )


def discover_tools(tools_dir: Path | str = "src/agent/tools") -> tuple[list, ToolDiscoveryResult]:
    """Discover and load tools from manifest-driven modules.

    Discovery process:
    1. Scan tools_dir for subdirectories (in sorted order).
    2. For each subdir, look for manifest.json.
    3. Load manifest, validate schema, check enabled flag.
    4. If enabled, import tool module and collect tool object.
    5. Detect and reject duplicate names.
    6. Skip invalid/malformed tools with warnings.

    Args:
        tools_dir: Path to tools directory (relative or absolute).
                   If None, uses the directory containing this registry.py file.

    Returns:
        (tools_list, result)
        - tools_list: List of loaded tool objects (LangChain @tool decorated).
        - result: ToolDiscoveryResult with diagnostics (loaded/skipped/failed).
    """
    result = ToolDiscoveryResult()
    tools = []

    # Compute default tools directory from registry location
    if tools_dir is None:
        # Registry is at: backend/src/agent/tools/registry.py
        # So tools_dir is at: backend/src/agent/tools
        tools_path = Path(__file__).parent
    else:
        tools_path = Path(tools_dir)

        if not tools_path.is_absolute() and not tools_path.exists():
            backend_root = Path(__file__).resolve().parents[3]
            tools_path = backend_root / tools_path

    if not tools_path.exists():
        logger.debug(f"Tools directory not found: {tools_path}")
        return [], result

    # Iterate subdirectories in sorted order for deterministic behavior
    for item in sorted(tools_path.iterdir()):
        if not item.is_dir() or item.name.startswith("_"):
            continue

        folder_name = item.name
        manifest_path = item / "manifest.json"

        # Check for manifest file
        if not manifest_path.exists():
            result.skipped.append((folder_name, "no manifest.json"))
            logger.debug(f"Tool folder '{folder_name}': no manifest.json, skipped")
            continue

        # Load and validate manifest
        try:
            manifest = load_manifest_from_file(manifest_path)
            if manifest is None:
                result.skipped.append((folder_name, "manifest not found"))
                continue
        except ValueError as e:
            result.failed.append((folder_name, str(e)))
            logger.warning(f"Tool '{folder_name}': malformed manifest — {e}")
            continue

        # Check if disabled
        if not manifest.enabled:
            result.skipped.append((folder_name, "enabled=false"))
            logger.info(f"Tool '{manifest.name}': disabled (enabled=false)")
            continue

        # Check for duplicate names
        if manifest.name in {name for name, _ in result.loaded}:
            result.duplicate_names.add(manifest.name)
            result.failed.append(
                (folder_name, f"duplicate tool name: '{manifest.name}'")
            )
            logger.error(
                f"Tool '{manifest.name}' already loaded; duplicate in '{folder_name}' will be skipped"
            )
            continue

        # Import tool module
        try:
            module_name = f"src.agent.tools.{folder_name}.tool"
            module = importlib.import_module(module_name)

            # Find the tool object: by convention look for @tool decorated function
            # Strategy: check __all__ first, then look for common patterns
            tool_obj = None
            if hasattr(module, "__all__") and len(module.__all__) > 0:
                tool_obj = getattr(module, module.__all__[0], None)
            else:
                # Fallback: look for the tool by name pattern (e.g., get_prediction)
                tool_obj = getattr(module, manifest.name, None)

            if tool_obj is None:
                result.failed.append(
                    (folder_name, f"no callable found in {module_name}")
                )
                logger.warning(
                    f"Tool '{manifest.name}': no callable found in {module_name}"
                )
                continue

            tools.append(tool_obj)
            result.loaded.append((manifest.name, manifest))
            logger.info(f"Tool loaded: {manifest.name}")

        except ImportError as e:
            result.failed.append((folder_name, f"import error: {e}"))
            logger.warning(f"Tool '{folder_name}': could not import — {e}")
        except AttributeError as e:
            result.failed.append((folder_name, f"attribute error: {e}"))
            logger.warning(f"Tool '{folder_name}': attribute lookup failed — {e}")

    return tools, result


def get_langchain_tools(tools_dir: Path | str = "src/agent/tools") -> list:
    """Get runtime tool list: discovered tools, or fallback to static.

    This is the primary public API for the registry. It ensures:
    1. If tools are discovered, they are used.
    2. If discovery fails or finds no tools, fallback to static list is used.
    3. Duplicate names cause a startup error.

    Args:
        tools_dir: Path to tools directory.

    Returns:
        List of tool objects (LangChain @tool decorated).

    Raises:
        ValueError: If duplicate tool names are detected among enabled tools.
    """
    tools, result = discover_tools(tools_dir)

    # Hard fail on duplicates
    if result.duplicate_names:
        raise ValueError(
            f"Tool registry error: duplicate enabled tool names detected: {sorted(result.duplicate_names)}"
        )

    # Use discovered tools if any, otherwise fallback to static list
    if not tools:
        logger.info(
            f"No tools discovered ({result.summary()}); using fallback static list"
        )
        tools = _get_static_tools()

    return tools


def _get_static_tools() -> list:
    """Fallback: static tool list for backward compatibility.

    This is used only when discovery finds no valid tools.
    It ensures the system can boot even if manifests are misconfigured.
    """
    from src.agent.tools.data_info.tool import get_data_information
    from src.agent.tools.global_expl.tool import get_global_explanation
    from src.agent.tools.how_to_be.tool import explain_how_to_be_that
    from src.agent.tools.how_to_still.tool import explain_how_to_still_be_this
    from src.agent.tools.llm_opinion.tool import get_llm_opinion
    from src.agent.tools.local_expl.tool import get_local_explanation
    from src.agent.tools.model_info.tool import get_model_information
    from src.agent.tools.model_knowledge_glob.tool import glob_model_knowledge
    from src.agent.tools.model_knowledge_grep.tool import grep_model_knowledge
    from src.agent.tools.output_info.tool import get_output_information
    from src.agent.tools.performance.tool import get_model_performance
    from src.agent.tools.prediction.tool import get_prediction
    from src.agent.tools.why_not.tool import explain_why_not

    return [
        get_prediction,
        get_llm_opinion,
        get_global_explanation,
        get_local_explanation,
        get_model_performance,
        get_data_information,
        get_model_information,
        get_output_information,
        glob_model_knowledge,
        grep_model_knowledge,
        explain_why_not,
        explain_how_to_be_that,
        explain_how_to_still_be_this,
    ]


def bind_tools(llm):
    """Bind the runtime tool list to an LLM instance.

    Args:
        llm: A LangChain LLM that supports bind_tools().

    Returns:
        The LLM with tools bound.
    """
    tools = get_langchain_tools()
    return llm.bind_tools(tools)


# Module-level TOOLS: populated at import time
# This is used by graph.py at startup
TOOLS = get_langchain_tools()
