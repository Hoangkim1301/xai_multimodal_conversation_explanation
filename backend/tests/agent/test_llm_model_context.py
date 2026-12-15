from src.agent.context import XAIContext, llm_model


def test_llm_model_is_none_without_a_choice():
    assert llm_model(None) is None
    assert llm_model(XAIContext()) is None
    assert llm_model(XAIContext(llm_model="  ")) is None


def test_llm_model_returns_the_trimmed_choice():
    assert llm_model(XAIContext(llm_model=" qwen-3.8-27b ")) == "qwen-3.8-27b"
