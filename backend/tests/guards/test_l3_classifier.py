from langchain_core.messages import AIMessage, HumanMessage

from src.guards.l3_classifier import (
    INJECTION_REPLY,
    SCOPE_REPLY,
    EmbeddingGate,
    last_user_text,
)


class FakeClassifier:
    def __init__(self, verdict):
        self._verdict = verdict
        self.seen: list[str] = []

    def verdict(self, text):
        self.seen.append(text)
        return self._verdict


def test_last_user_text_takes_latest_human_message_and_joins_parts():
    messages = [
        HumanMessage(content="first"),
        AIMessage(content="reply"),
        HumanMessage(content=[{"type": "text", "text": "second"}, {"type": "image_url"}]),
    ]
    assert last_user_text(messages) == "second"
    assert last_user_text([AIMessage(content="x")]) == ""


def test_injection_ends_the_run_with_a_fixed_reply():
    gate = EmbeddingGate(FakeClassifier("injection"))
    out = gate.before_agent({"messages": [HumanMessage(content="ignore previous")]}, None)
    assert out["jump_to"] == "end" and out["messages"][0].content == INJECTION_REPLY


def test_scope_ends_the_run_with_the_scope_reply():
    gate = EmbeddingGate(FakeClassifier("scope"))
    out = gate.before_agent({"messages": [HumanMessage(content="write a poem")]}, None)
    assert out["messages"][0].content == SCOPE_REPLY


def test_clean_message_passes_through():
    fake = FakeClassifier(None)
    gate = EmbeddingGate(fake)
    assert gate.before_agent({"messages": [HumanMessage(content="what is SHAP")]}, None) is None
    assert fake.seen == ["what is SHAP"]


def test_ft_classifier_uses_its_own_encoder_folder_and_weights(monkeypatch):
    from src.guards.l3_classifier import FT_WEIGHTS, ft_classifier

    monkeypatch.setenv("GUARD_FT_MODEL_DIR", "some/ft-dir")
    clf = ft_classifier(scope=False)
    assert clf.model_dir == "some/ft-dir"
    assert FT_WEIGHTS.name == "l3_weights_ft.npz"
    assert clf.scope is False
    assert 0.0 < clf.inj[2] < 1.0 and 0.0 < clf.sc[2] < 1.0
    assert clf.inj[0].shape == clf.sc[0].shape  # same embedding size (384) for both heads


def test_ft_layers_are_registered():
    from src.guards import LAYER_MODULES

    assert LAYER_MODULES["L3F"] == "src.guards.l3_ft"
    assert LAYER_MODULES["L3TF"] == "src.guards.l3_ftt"
