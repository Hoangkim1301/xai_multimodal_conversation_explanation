from langchain_core.messages import AIMessage
from src.agent.llm.reasoning import text_block, thinking_block
from src.api.routes import title


class FakeLLM:
    def invoke(self, messages):
        return AIMessage(content=[thinking_block("Short question."), text_block("Budget review")])


async def test_title_strips_reasoning_blocks(monkeypatch):  # Review focus 5
    monkeypatch.setattr(title, "create_llm", lambda **kwargs: FakeLLM())

    response = await title.generate_title(
        title.TitleRequest(messages=[{"role": "user", "content": "Explain the budget model"}])
    )

    assert response.title == "Budget review"
