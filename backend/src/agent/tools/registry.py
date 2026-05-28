from src.agent.tools.prediction import get_prediction

TOOLS = [get_prediction]


def bind_tools(llm):
    """Bind the XAI tool list to an LLM instance."""
    return llm.bind_tools(TOOLS)
