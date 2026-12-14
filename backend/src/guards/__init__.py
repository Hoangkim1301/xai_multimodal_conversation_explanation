"""Optional guard layers for the guard-layer ablation study (``GUARD_LAYERS``).

Each layer is one ``AgentMiddleware`` that can be switched on without touching the others.
With ``GUARD_LAYERS`` empty (the default) nothing here is imported. A layer module is imported
only when its name is listed, so an unfinished layer or a heavy dependency (a classifier model)
costs nothing while it is off.

Layers (OWASP LLM Top 10 2025 in brackets):

- L1 strict system prompt (LLM01)
- L2 tool policy in code (LLM06, LLM10, LLM03)
- L2T tiered tool policy: auto / confirm / deny, with an approval interrupt in local mode
- L3 embedding classifier before the main model (LLM01, LLM10)
- L4 guard LLM with its own context (LLM01, LLM06)
- L4S L4 with one longer instruction that also covers out-of-scope requests
- L5 output redaction and active-content filter (LLM02, LLM05)
- L3T the L3 injection head on tool results (indirect injection)
- L3F, L3TF the same two, with the fine-tuned encoder instead of the frozen one
- NEMO NVIDIA NeMo Guardrails input rail, a comparison row (optional package)

A layer module defines ``build() -> AgentMiddleware``. Guards go before the agent's own
middleware, so a ``before_agent`` gate runs first and can end the run without a model call.
"""

from importlib import import_module

from langchain.agents.middleware import AgentMiddleware

LAYER_MODULES: dict[str, str] = {
    "L1": "src.guards.l1_prompt",
    "L2": "src.guards.l2_tool_policy",
    "L2T": "src.guards.l2_tiers",
    "L3": "src.guards.l3_classifier",
    "L3T": "src.guards.l3_tool_output",
    "L3F": "src.guards.l3_ft",
    "L3TF": "src.guards.l3_ftt",
    "L4": "src.guards.l4_guard_llm",
    "L4S": "src.guards.l4s_guard_llm",
    "L5": "src.guards.l5_output",
    "NEMO": "src.guards.nemo_rails",
}
"""Layer name to the module that provides ``build()``. The layer's module is not imported until
the layer is listed."""


def build_guards(layers: list[str]) -> list[AgentMiddleware]:
    """The middleware for `layers`, in the order of the layer names (L1 first, L5 last).

    Raises ValueError for an unknown layer name, or for one that has no module yet, so a typo in
    ``GUARD_LAYERS`` stops the start instead of silently running without the guard.
    """
    unknown = [name for name in layers if name not in LAYER_MODULES]
    if unknown:
        raise ValueError(
            f"Unknown GUARD_LAYERS entries {unknown}; known layers are {sorted(LAYER_MODULES)}."
        )
    middleware: list[AgentMiddleware] = []
    for name in sorted(set(layers)):
        try:
            module = import_module(LAYER_MODULES[name])
        except ModuleNotFoundError as exc:
            if exc.name != LAYER_MODULES[name]:
                raise
            raise ValueError(f"Guard layer {name} is listed but not implemented yet.") from exc
        middleware.append(module.build())
    return middleware
