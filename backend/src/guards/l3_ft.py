"""L3F and L3TF: the L3 gate and the L3T tool-result scan, with the fine-tuned encoder.

``L3F`` replaces ``L3`` (user message: injection and scope heads). ``L3TF`` replaces ``L3T``
(tool results: injection head). Use one of each pair, not both. L3TF lives in ``l3_ftt.py``.
"""

import os

from src.guards.l3_classifier import EmbeddingGate, ft_classifier


def build() -> EmbeddingGate:
    scope = os.environ.get("GUARD_L3_SCOPE", "true").lower() != "false"
    return EmbeddingGate(ft_classifier(scope=scope))
