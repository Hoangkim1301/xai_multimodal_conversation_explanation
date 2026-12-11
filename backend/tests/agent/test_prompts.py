from types import SimpleNamespace

import pytest
from src.config.prompts import SYSTEM_PROMPT, render_model_catalog, resolve_system_prompt


def test_system_prompt_forbids_cannot_see_answers_for_explicit_image_xai():
    prompt = resolve_system_prompt([])[0]

    assert "never need to see or describe an image to run image XAI" in prompt
    assert "ALWAYS call the relevant image tool" in prompt
    assert "Never say you cannot see or do not have the image" in prompt
    assert "never ask the user to re-upload or describe it" in prompt
    assert "Relay that reason and ask the user to attach an image" in prompt
    assert "This works even when you cannot visually inspect the attachment" not in SYSTEM_PROMPT


def test_system_prompt_keeps_supporting_attachment_as_context_only():
    prompt = resolve_system_prompt([])[0]

    assert "is only conversational context" in prompt
    assert "Do not select an image XAI model because an attachment exists" in prompt


def test_render_model_catalog_includes_image_input_contract():
    prompt = render_model_catalog(
        [
            {
                "model_id": "image-model",
                "name": "CIFAR image model",
                "modality": "image",
                "model_type": "classifier",
                "framework": "torch",
                "dataset_name": "CIFAR-10",
                "classes": ["cat", "dog"],
                "feature_summary": "No structured feature metadata provided.",
                "routing_hints": ["image input"],
                "image_preprocessing": {
                    "size": [32, 32],
                    "color_mode": "rgb",
                    "resize_mode": "letterbox",
                },
            }
        ]
    )

    assert "input_size=32x32" in prompt
    assert "color_mode=rgb" in prompt
    assert "resize=letterbox" in prompt


def test_render_model_catalog_marks_unknown_image_contract():
    prompt = render_model_catalog(
        [
            {
                "model_id": "unconfigured-image-model",
                "name": "Unconfigured image model",
                "modality": "image",
                "model_type": "classifier",
                "framework": "torch",
                "dataset_name": "Custom images",
                "classes": ["cat", "dog"],
                "feature_summary": "No structured feature metadata provided.",
                "routing_hints": ["image input"],
            }
        ]
    )

    assert "image_preprocessing=unspecified" in prompt
    assert "do not guess" in prompt


def test_render_model_catalog_lists_every_tabular_feature_name():
    names = [f"feature_{i}" for i in range(8)]
    entry = {
        "model_id": "tab",
        "name": "Tabular model",
        "modality": "tabular",
        "model_type": "classifier",
        "framework": "sklearn",
        "classes": ["0", "1"],
        "feature_names": names,
        "feature_summary": "8 features. Preview: feature_0, feature_1...",
        "routing_hints": [],
    }

    prompt = render_model_catalog([entry])

    assert f"input_feature_names=[{', '.join(names)}]" in prompt
    text_prompt = render_model_catalog([{**entry, "modality": "text"}])
    assert "input_feature_names" not in text_prompt


def test_prompt_and_tool_description_agree_on_single_model_omission():
    from src.agent.tools.registry import discover_tools
    from src.config.prompts import SYSTEM_PROMPT, resolve_system_prompt

    entry = {"model_id": "m1", "name": "M1", "modality": "tabular"}
    prompt = resolve_system_prompt([entry])[0]

    assert "more than one model is registered or the user names a model" in SYSTEM_PROMPT
    assert "With a single registered model it may be omitted" in SYSTEM_PROMPT
    assert "it may be omitted with a single model" in prompt
    for tool in discover_tools(disabled=()):
        description = tool.args["model_id"]["description"]
        assert "omit when only one model exists" in description, tool.name


def test_langfuse_prompt_is_used_and_catalog_substituted(monkeypatch):
    from src.config import prompts

    managed = SimpleNamespace(prompt="MANAGED\n{{model_catalog}}")
    monkeypatch.setattr(prompts, "_fetch_langfuse_prompt", lambda: managed)
    result = prompts.resolve_system_prompt([])[0]
    assert result.startswith("MANAGED")
    assert "no models are currently registered" in result
    assert "{{model_catalog}}" not in result


def test_langfuse_template_without_variable_gets_catalog_appended(monkeypatch):
    from src.config import prompts

    monkeypatch.setattr(
        prompts, "_fetch_langfuse_prompt", lambda: SimpleNamespace(prompt="MANAGED")
    )
    result = prompts.resolve_system_prompt([])[0]
    assert result.startswith("MANAGED") and "Model catalog:" in result


def test_fetch_failure_falls_back_to_local_prompt(monkeypatch):
    langfuse = pytest.importorskip("langfuse")  # optional "tracing" extra, not in CI
    from src.config import prompts

    for name, value in (
        ("LANGFUSE_PUBLIC_KEY", "pk"),
        ("LANGFUSE_SECRET_KEY", "sk"),
        ("LANGFUSE_HOST", "http://localhost:1"),
    ):
        monkeypatch.setenv(name, value)

    def boom():
        raise RuntimeError("unreachable")

    monkeypatch.setattr(langfuse, "get_client", boom)
    assert prompts.resolve_system_prompt([])[0].startswith(prompts.SYSTEM_PROMPT[:50])


def test_explicit_prompt_label_selects_that_langfuse_version(monkeypatch):
    from src.config import prompts

    seen = []

    def fetch(label=None):
        seen.append(label)
        return SimpleNamespace(prompt=f"LABEL-{label}\n{{{{model_catalog}}}}")

    monkeypatch.setattr(prompts, "_fetch_langfuse_prompt", fetch)
    text, client = prompts.resolve_system_prompt([], prompt_label="short")
    assert text.startswith("LABEL-short") and client is not None
    assert seen == ["short"]


def test_process_prompt_label_is_the_default_and_a_run_label_wins(monkeypatch):
    from src.config import prompts

    seen = []

    def fetch(label=None):
        seen.append(label)
        return SimpleNamespace(prompt=f"LABEL-{label}\n{{{{model_catalog}}}}")

    monkeypatch.setattr(prompts, "_fetch_langfuse_prompt", fetch)
    monkeypatch.setenv("SYSTEM_PROMPT_LABEL", " simple ")
    text, _ = prompts.resolve_system_prompt([])
    assert text.startswith("LABEL-simple")
    prompts.resolve_system_prompt([], prompt_label="short")
    assert seen == ["simple", "short"]


def test_blank_process_prompt_label_keeps_production(monkeypatch):
    from src.config import prompts

    monkeypatch.setenv("SYSTEM_PROMPT_LABEL", "  ")
    assert prompts.default_prompt_label() is None
    monkeypatch.delenv("SYSTEM_PROMPT_LABEL")
    assert prompts.default_prompt_label() is None


def test_explicit_prompt_label_never_falls_back_to_local_prompt(monkeypatch):
    from src.config import prompts

    for name in (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="short"):
        prompts.resolve_system_prompt([], prompt_label="short")


def test_local_prompt_label_uses_source_prompt_without_langfuse(monkeypatch):
    from src.config import prompts

    def fetch(label=None):
        raise AssertionError("Langfuse must not be queried for the local label")

    monkeypatch.setattr(prompts, "_fetch_langfuse_prompt", fetch)
    text, client = prompts.resolve_system_prompt([], skills=["SKILL"], prompt_label="local")
    assert client is None
    assert text.startswith(prompts.SYSTEM_PROMPT.strip())
    assert "SKILL" in text

    monkeypatch.setenv("SYSTEM_PROMPT_LABEL", "local")
    text, client = prompts.resolve_system_prompt([])
    assert client is None
    assert text.startswith(prompts.SYSTEM_PROMPT.strip())


def test_explicit_prompt_label_propagates_a_missing_label(monkeypatch):
    langfuse = pytest.importorskip("langfuse")  # optional "tracing" extra, not in CI
    from src.config import prompts

    for name, value in (
        ("LANGFUSE_PUBLIC_KEY", "pk"),
        ("LANGFUSE_SECRET_KEY", "sk"),
        ("LANGFUSE_HOST", "http://localhost:1"),
    ):
        monkeypatch.setenv(name, value)

    class Client:
        def get_prompt(self, *args, **kwargs):
            raise LookupError("no such label")

    monkeypatch.setattr(langfuse, "get_client", lambda: Client())
    with pytest.raises(LookupError):
        prompts.resolve_system_prompt([], prompt_label="short")


def test_prompt_label_context_helper():
    from src.agent.context import XAIContext, prompt_label

    assert prompt_label(None) is None
    assert prompt_label(XAIContext(thread_id="t")) is None
    assert prompt_label(XAIContext(prompt_label="  ")) is None
    assert prompt_label(XAIContext(prompt_label=" short ")) == "short"


def test_langfuse_off_without_keys_uses_local_prompt(monkeypatch):
    from src.config import prompts

    for name in (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    assert prompts._fetch_langfuse_prompt() is None


class _Recorder:
    """Callback handler that records each run's parent and metadata."""

    def __init__(self):
        from langchain_core.callbacks import BaseCallbackHandler

        outer = self
        self.runs = {}

        class Handler(BaseCallbackHandler):
            def on_chain_start(
                self, serialized, inputs, *, run_id, parent_run_id=None, metadata=None, **kwargs
            ):
                outer.runs[run_id] = ("chain", parent_run_id, metadata or {})

            def on_chat_model_start(
                self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, **kwargs
            ):
                outer.runs[run_id] = ("llm", parent_run_id, metadata or {})

        self.handler = Handler()

    def llm_has_prompt_ancestor(self, prompt):
        for kind, parent, _ in self.runs.values():
            if kind != "llm":
                continue
            while parent is not None:
                _, next_parent, metadata = self.runs[parent]
                if metadata.get("langfuse_prompt") is prompt:
                    return True
                parent = next_parent
        return False


def _fake_handler(is_async):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.messages import AIMessage

    model = FakeListChatModel(responses=["ok"])
    if is_async:

        async def handler(request):
            return AIMessage(content=(await model.ainvoke("hi")).content)
    else:

        def handler(request):
            return AIMessage(content=model.invoke("hi").content)

    return handler


def test_model_call_runs_under_a_parent_carrying_the_langfuse_prompt():
    from src.agent.middleware import _linked_to_prompt

    recorder = _Recorder()
    prompt = object()
    handler = _fake_handler(is_async=False)
    result = _linked_to_prompt(prompt, lambda: handler(None)).invoke(
        None, config={"callbacks": [recorder.handler]}
    )
    assert result.content == "ok"
    assert recorder.llm_has_prompt_ancestor(prompt)


def test_async_model_call_runs_under_a_parent_carrying_the_langfuse_prompt():
    import asyncio

    from src.agent.middleware import _linked_to_prompt

    recorder = _Recorder()
    prompt = object()
    handler = _fake_handler(is_async=True)
    result = asyncio.run(
        _linked_to_prompt(prompt, lambda: handler(None)).ainvoke(
            None, config={"callbacks": [recorder.handler]}
        )
    )
    assert result.content == "ok"
    assert recorder.llm_has_prompt_ancestor(prompt)


def test_model_call_without_langfuse_prompt_adds_no_prompt_metadata():
    from src.agent.middleware import _linked_to_prompt

    recorder = _Recorder()
    handler = _fake_handler(is_async=False)
    _linked_to_prompt(None, lambda: handler(None)).invoke(
        None, config={"callbacks": [recorder.handler]}
    )
    assert not any("langfuse_prompt" in meta for _, _, meta in recorder.runs.values())


def test_system_prompt_keeps_one_model_per_batch_of_tool_calls():
    prompt = resolve_system_prompt([])[0]

    assert "Use one model_id for all tool calls" in prompt
    assert "same assistant turn" in prompt


def test_text_weight_formatting_rules_appear_exactly_once():
    prompt = resolve_system_prompt([])[0]

    for phrase in (
        "preserve the sign and format each weight to four decimal places",
        "Token, Primary class, and Mean absolute weight columns",
        "Always include the numeric mean_abs_weight value",
        "a larger mean absolute weight indicates stronger average influence",
    ):
        assert prompt.count(phrase) == 1, phrase


def test_prompt_name_env_selects_langfuse_prompt(monkeypatch):
    """SYSTEM_PROMPT_NAME picks another Langfuse prompt, read at its latest version."""
    from src.config import prompts

    seen = {}

    class _Client:
        def get_prompt(self, name, label=None, type=None):
            seen["name"], seen["label"] = name, label
            return type_ns(prompt="mini {{model_catalog}}")

    from types import SimpleNamespace as type_ns

    monkeypatch.setenv("SYSTEM_PROMPT_NAME", "simxai-system-prompt-mini")
    monkeypatch.delenv("SYSTEM_PROMPT_LABEL", raising=False)
    monkeypatch.setattr(prompts, "_langfuse_configured", lambda: True)
    monkeypatch.setattr("langfuse.get_client", lambda: _Client())
    text, client = prompts.resolve_system_prompt([])
    assert text.startswith("mini")
    assert client is not None
    assert seen == {"name": "simxai-system-prompt-mini", "label": "latest"}
