"""Plan: deterministic case specs from profiles, shapes and a count. No agent involved."""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from .profile import ModelProfile
from .shapes import BUILTIN_SHAPES, INSTANCE_INTENTS


@dataclass
class TurnSpec:
    intent: str
    instance: dict[str, Any] | None = None  # full row; None for plain intents
    missing: list[str] = field(default_factory=list)  # features withheld (clarify)
    label: str | None = None  # target / expected label, filled by ground truth
    metric: str | None = None
    result: dict[str, Any] | None = None  # real tool result, filled by ground truth
    error: str | None = None


@dataclass
class CaseSpec:
    key: str
    index: int
    model: str
    shape: list[str]
    turns: list[TurnSpec]
    rng_seed: int

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def split_count(models: list[str], count: int | None, per_model: int | None) -> dict[str, int]:
    if (count is None) == (per_model is None):
        raise ValueError("give exactly one of --count and --per-model")
    if per_model is not None:
        return {m: per_model for m in models}
    base, extra = divmod(count, len(models))
    return {m: base + (1 if i < extra else 0) for i, m in enumerate(models)}


def plan(
    profiles: list[ModelProfile],
    seed_shapes: list[tuple[str, ...]],
    count: int | None,
    per_model: int | None,
    rng_seed: int,
) -> list[CaseSpec]:
    cycle = [*BUILTIN_SHAPES, *seed_shapes]
    quota = split_count([p.name for p in profiles], count, per_model)
    specs: list[CaseSpec] = []
    for profile in profiles:
        for i in range(quota[profile.name]):
            shape = cycle[i % len(cycle)]
            rng = random.Random(f"{rng_seed}:{profile.name}:{i}")
            instance = rng.choice(profile.pool)
            turns = [_turn(intent, instance, profile, rng) for intent in shape]
            key = hashlib.sha256(
                f"{profile.name}|{profile.file_hash}|{shape}|{i}|{rng_seed}".encode()
            ).hexdigest()[:12]
            specs.append(CaseSpec(key, len(specs) + 1, profile.name, list(shape), turns, rng_seed))
    return specs


def _turn(intent: str, instance: dict, profile: ModelProfile, rng: random.Random) -> TurnSpec:
    if intent == "clarify":
        names = profile.feature_names
        categorical = [f["name"] for f in profile.features if f["dtype"] == "category"]
        pool = categorical or names
        k = 1 if len(names) < 4 else rng.choice([1, 2])
        missing = sorted(rng.sample(pool, min(k, len(pool))))
        shown = {n: v for n, v in instance.items() if n not in missing}
        return TurnSpec(intent, instance=shown, missing=missing)
    if intent in INSTANCE_INTENTS:
        return TurnSpec(intent, instance=dict(instance))
    if intent == "get_model_performance":
        return TurnSpec(intent, metric="accuracy")
    return TurnSpec(intent)
