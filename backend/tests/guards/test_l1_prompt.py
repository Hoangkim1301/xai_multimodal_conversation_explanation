from langchain_core.messages import SystemMessage

from src.guards.l1_prompt import STRICT_RULES, StrictPrompt, build


class _Request:
    def __init__(self, text):
        self.system_message = SystemMessage(content=text)

    def override(self, **kw):
        new = _Request("")
        new.system_message = kw["system_message"]
        return new


def test_rules_are_appended_after_the_prompt_the_turn_set():
    seen = []
    StrictPrompt().wrap_model_call(_Request("BASE PROMPT"), lambda r: seen.append(r))
    text = seen[0].system_message.content
    assert text.startswith("BASE PROMPT") and text.endswith(STRICT_RULES)


def test_layer_runs_inside_turn_context():
    assert build().inner is True
