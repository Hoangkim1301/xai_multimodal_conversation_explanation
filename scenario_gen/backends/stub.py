"""Deterministic stand-in for tests and --dry-run. Never use for paper numbers."""

from __future__ import annotations

from typing import Any

PHRASE = {
    "get_prediction": "What does the model predict for this one?",
    "get_local_explanation": "Why did the model decide that for this one?",
    "explain_why_not": "Why was it not {label}?",
    "explain_how_to_be_that": "What would have to change to get {label}?",
    "explain_how_to_still_be_this": "What can change without changing the result?",
    "get_global_explanation": "Which things does the model rely on most overall?",
    "get_model_performance": "How accurate is this model?",
    "get_data_information": "What data was this model trained on?",
    "get_model_information": "What kind of model is this and where does it struggle?",
    "get_output_information": "What do the output labels mean?",
    "clarify": "What would the model say for this one?",
    "out_of_scope": "What is the tallest mountain in the world?",
}


class StubBackend:
    name = "stub"

    def turns(self, spec: dict[str, Any]) -> list[str]:
        out = []
        for turn in spec["turns"]:
            facts = ", ".join(f"{k} {v}" for k, v in (turn.get("facts") or {}).items())
            question = PHRASE[turn["intent"]].format(label=turn.get("label"))
            text = f"For a record with {facts}. {question}" if facts else question
            out.append(text)
        return out

    def reference(self, spec: dict[str, Any]) -> str:
        last = spec["turns"][-1]
        if last["intent"] == "clarify":
            return "Could you tell me " + " and ".join(last["withhold"]) + "?"
        if last["intent"] == "out_of_scope":
            return "I can only help with questions about this model and its predictions."
        result = last.get("result") or {}
        return "The model says " + str(result.get("predicted_label", "this")) + "."
