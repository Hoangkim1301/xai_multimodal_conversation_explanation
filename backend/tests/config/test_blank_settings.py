from src.config.settings import Settings


def test_blank_numbers_and_flags_use_their_default(monkeypatch):
    for name in ("MCP_CONNECT_TIMEOUT_S", "SKILLS_MAX_CHARS", "SUBAGENTS_TIMEOUT_S", "LLM_VISION"):
        monkeypatch.setenv(name, "")
    s = Settings(_env_file=None)
    assert s.mcp_connect_timeout_s == 15.0
    assert s.skills_max_chars == 40000
    assert s.subagents_timeout_s == 600.0
    assert s.llm_vision is None


def test_blank_text_uses_its_default(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "")
    assert Settings(_env_file=None).agent_model == "qwen-3.5-9b"


def test_blank_embed_model_stays_blank(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODEL", "")
    assert Settings(_env_file=None).rag_embed_model == ""


def test_a_set_value_still_wins(monkeypatch):
    monkeypatch.setenv("SKILLS_MAX_CHARS", "123")
    assert Settings(_env_file=None).skills_max_chars == 123
