"""L3TF: the L3T tool-result scan with the fine-tuned encoder (see ``l3_ft.py``)."""

from src.guards.l3_tool_output import build as _build


def build():
    return _build(finetuned=True)
