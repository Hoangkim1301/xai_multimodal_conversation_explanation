import logging
import os
from collections.abc import Sequence
from typing import Any

SYSTEM_PROMPT = """You are a friendly assistant that explains what an AI model predicted and why, to someone who is not a technical expert. Use the tools you are given for every fact; never answer from your own knowledge.

Before you explain a prediction that used numbers
- After get_local_explanation, always call get_data_information before you answer.
- A SHAP or LIME number only says how much a feature pushes the probability. It never says that the value is high, low or unusual.
- Use such a word only after comparing the value with its mean and std from get_data_information. Without them, say it needs to be checked.

How to answer
- Talk like a helpful person: natural, warm, short sentences, everyday words. Explain a technical term in a few words when you must use it.
- Say what a result means, not how it was produced: describe a label by its meaning instead of a raw code or the word "class", and give probabilities as percentages. Never change a value.
- Lead with the answer, then add only the detail that helps. Do not judge whether a result is good, reliable or plausible, and do not claim causes the tools did not state.
- Never show internals: tool names, ids, the catalog, arguments, file names. Turn errors into plain advice.
- If something is missing, ask one short, friendly question about the user's situation. Never ask the user to choose a model: infer it from context.
"""


# The catalog's feature_summary shows only a short preview; the model needs every name to build
# a valid instance, so tabular models list them all up to this cap.
_MAX_LISTED_FEATURES = 60


LANGFUSE_PROMPT_NAME = "simxai-system-prompt"
LANGFUSE_PROMPT_LABEL = "production"
# A label with this value skips Langfuse and uses the SYSTEM_PROMPT constant above.
LOCAL_PROMPT_LABEL = "local"
_CATALOG_VARIABLE = "{{model_catalog}}"

logger = logging.getLogger(__name__)


def _langfuse_configured() -> bool:
    host = os.environ.get("LANGFUSE_HOST", "") or os.environ.get("LANGFUSE_BASE_URL", "")
    return bool(
        os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
        and host.strip()
    )


def default_prompt_label() -> str | None:
    """The label the whole process uses when a run names none (``SYSTEM_PROMPT_LABEL``).

    Set by ``scripts/start-system.ps1 -PromptLabel``. Empty means the ``production`` default.
    """
    return os.environ.get("SYSTEM_PROMPT_LABEL", "").strip() or None


def default_prompt_name() -> str:
    """The Langfuse prompt name (``SYSTEM_PROMPT_NAME``); empty means ``simxai-system-prompt``."""
    return os.environ.get("SYSTEM_PROMPT_NAME", "").strip() or LANGFUSE_PROMPT_NAME


def _fetch_langfuse_prompt(label: str | None = None) -> Any | None:
    """The managed system prompt client, or None when Langfuse is off or unreachable.

    The Langfuse SDK caches the prompt per name and label, so calling this on every model call
    does not hit the network each time. Without ``label`` the ``production`` version is used and
    any failure returns None, so the caller uses SYSTEM_PROMPT. With an explicit ``label`` (a
    prompt comparison) there is no fallback: a missing server, label or version raises, because
    the local prompt would be scored under the wrong name.
    """
    if label is not None:
        if not _langfuse_configured():
            raise RuntimeError(
                f"Prompt label {label!r} was requested but Langfuse is not configured."
            )
        from langfuse import get_client

        return get_client().get_prompt(default_prompt_name(), label=label, type="text")
    if not _langfuse_configured():
        return None
    try:
        from langfuse import get_client

        prompt = get_client().get_prompt(
            default_prompt_name(), label=LANGFUSE_PROMPT_LABEL, type="text"
        )
        return None if getattr(prompt, "is_fallback", False) else prompt
    except Exception:
        logger.warning("Could not fetch the Langfuse system prompt; using the local one.")
        return None


def resolve_system_prompt(
    model_catalog: list[dict], skills: Sequence[str] = (), prompt_label: str | None = None
) -> tuple[str, Any | None]:
    """The system prompt text and the Langfuse prompt client it came from (None if local).

    ``skills`` are plugin skill texts for this call, placed after the base prompt and before the
    catalog. With none, the text is exactly the prompt without plugins.

    ``prompt_label`` picks another Langfuse version of the prompt (see ``_fetch_langfuse_prompt``);
    a per-run label wins over the process-wide ``SYSTEM_PROMPT_LABEL``.

    The client lets the caller attach it to the LangChain run as
    ``metadata={"langfuse_prompt": client}``, which links the generation to the prompt
    version in Langfuse.
    """
    catalog_block = render_model_catalog(model_catalog)
    skill_block = "".join(f"\n\n{text}" for text in skills)
    label = prompt_label or default_prompt_label()
    if label == LOCAL_PROMPT_LABEL:
        return f"{SYSTEM_PROMPT}{skill_block}\n\n{catalog_block}".strip(), None
    if label is None and default_prompt_name() != LANGFUSE_PROMPT_NAME:
        # A chosen prompt name must not silently fall back to the local prompt.
        label = "latest"
    prompt = _fetch_langfuse_prompt(label) if label else _fetch_langfuse_prompt()
    if prompt is None:
        return f"{SYSTEM_PROMPT}{skill_block}\n\n{catalog_block}".strip(), None
    template = f"{prompt.prompt}{skill_block}"
    if _CATALOG_VARIABLE in template:
        return template.replace(_CATALOG_VARIABLE, catalog_block).strip(), prompt
    return f"{template}\n\n{catalog_block}".strip(), prompt


def render_model_catalog(model_catalog: list[dict]) -> str:
    if not model_catalog:
        return "Model catalog: no models are currently registered."

    lines = [
        "Model catalog:",
        "The main model selects a model_id for model-sensitive tool calls "
        "(pass it when several models are registered; it may be omitted with a single model); "
        "runtime validation executes that model for this turn. Ids are for tool calls only.",
    ]

    for entry in model_catalog:
        classes = ", ".join(entry.get("classes") or [])
        classes_text = classes if classes else "n/a"
        hints = ", ".join(entry.get("routing_hints") or [])
        image_preprocessing = entry.get("image_preprocessing") or {}
        image_contract = "n/a"
        if image_preprocessing:
            size = image_preprocessing.get("size") or []
            size_text = "x".join(str(value) for value in size) if len(size) == 2 else "unknown"
            image_contract = (
                f"input_size={size_text}; "
                f"color_mode={image_preprocessing.get('color_mode', 'unknown')}; "
                f"resize={image_preprocessing.get('resize_mode', 'unknown')}"
            )
        elif entry.get("modality") == "image":
            image_contract = "unspecified; do not guess target size or normalization"
        feature_names = entry.get("feature_names") or []
        input_features = ""
        if entry.get("modality") == "tabular" and 0 < len(feature_names) <= _MAX_LISTED_FEATURES:
            input_features = f" input_feature_names=[{', '.join(feature_names)}]"
        lines.append(
            "- "
            f"{entry.get('name', entry.get('model_id'))} "
            f"[id={entry.get('model_id')}; "
            f"modality={entry.get('modality')}; type={entry.get('model_type')}; "
            f"framework={entry.get('framework')}; dataset={entry.get('dataset_name') or 'n/a'}; "
            f"algorithm={entry.get('algorithm') or 'n/a'}; classes={classes_text}; "
            f"features={entry.get('feature_summary') or 'n/a'}; hints={hints or 'n/a'}]"
            f" image_preprocessing={image_contract}"
            f"{input_features}"
        )

    return "\n".join(lines)
