"""SIMXAI Response Generation Algorithm (Algorithm 1 from the paper).

Steps:
1. DECIDE_TOOL_USAGE(q, H, T) -> None | tool_name
2. SELECT_TOOL(q, H, T) -> tool_name
3. EXTRACT_ARGUMENTS(tool, q, H) -> args_dict
4. while not VALID(args, tool):
     a. FIND_MISSING_ARGUMENTS(args, tool) -> missing_list
     b. SEARCH_IN_DIALOGUE(missing, H) -> filled_args
     c. if filled: UPDATE_ARGUMENTS(args, filled)
     d. else: ASK_USER_FOR_CLARIFICATION(missing)
5. CALL_TOOL(tool, args) -> output
6. GENERATE_RESPONSE(q, H, output) -> response

In LangGraph:
- Steps 1-3 happen automatically in the agent node (LLM tool calling).
- Step 4: the create_agent loop lets the model retry; the guard middleware refuses invalid
  calls with not_executed ToolMessages, and the model asks the user in its own reply.
- Step 5 is the ToolNode.
- Step 6 is the agent generating the final response.

Fallback note (important for M2):
Modern tool-calling LLMs (GPT-4, Claude, Llama 3.1+) naturally ask for
missing information in a follow-up message. If implementing the full
clarification graph (Step 4d with interrupt) proves too complex before
the demo deadline, the simpler react-agent graph is acceptable as a
fallback — the LLM will still ask clarifying questions, just through
natural conversation flow rather than structured graph interrupts.
"""


def find_missing_arguments(
    args: dict,
    spec_name: str,
    feature_names: list[str] | None = None,
) -> list[str]:
    """Determine which required arguments are missing or empty.

    Used by the clarification node (Phase 8) to ask the user for
    missing values.

    Args:
        args: The currently provided arguments.
        spec_name: Name of the function (matches FUNCTION_SPECS keys).
        feature_names: Available feature names for instance validation.

    Returns:
        List of missing argument names.
    """
    from src.conv.validator import validate_args

    result = validate_args(args, spec_name, feature_names)
    return result.missing_args
