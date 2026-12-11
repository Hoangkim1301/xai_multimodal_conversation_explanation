"""Unit tests with a fake profile: no backend, no LLM."""

import pytest

from scenario_gen import checks
from scenario_gen.backends.coding_agent import first_json
from scenario_gen.plan import plan, split_count
from scenario_gen.profile import ModelProfile
from scenario_gen.shapes import BUILTIN_SHAPES
from scenario_gen.validator import StubValidator


def profile() -> ModelProfile:
    pool = [{"age": 30 + i, "bp": 110 + i, "smoker": i % 2, "job": "a" if i % 2 else "b"}
            for i in range(20)]
    feats = [{"name": "age", "dtype": "int"}, {"name": "bp", "dtype": "int"},
             {"name": "smoker", "dtype": "int"}, {"name": "job", "dtype": "category"}]
    return ModelProfile("m", "id", "tabular", ["high", "low"], feats, pool, "h")


def test_split_count():
    assert split_count(["a", "b", "c"], 5, None) == {"a": 2, "b": 2, "c": 1}
    assert split_count(["a", "b"], None, 3) == {"a": 3, "b": 3}
    with pytest.raises(ValueError):
        split_count(["a"], None, None)


def test_plan_is_deterministic_and_covers_functions_first():
    a = plan([profile()], [], 5, None, 7)
    b = plan([profile()], [], 5, None, 7)
    assert [s.to_json() for s in a] == [s.to_json() for s in b]
    assert [tuple(s.shape) for s in a] == BUILTIN_SHAPES[:5]
    assert plan([profile()], [], 5, None, 8)[0].turns[0].instance != a[0].turns[0].instance


def test_slots_reject_missing_and_extra_numbers():
    p = profile()
    spec = plan([p], [], 1, None, 1)[0]
    facts = spec.turns[0].instance
    good = f"age {facts['age']} bp {facts['bp']} smoker {facts['smoker']} what now?"
    assert checks.check_slots(spec, p, [good])[0]
    assert not checks.check_slots(spec, p, ["what would it say?"])[0]
    assert not checks.check_slots(spec, p, [good + " also 999"])[0]
    assert not checks.check_slots(spec, p, [good, good])[0]


def test_leak_and_round_trip():
    assert not checks.check_leak(["please call get_prediction"], {"get_prediction"})[0]
    assert not checks.check_leak(["run get prediction"], {"get_prediction"})[0]
    assert checks.check_leak(["what does it say"], {"get_prediction"})[0]
    p = profile()
    spec = plan([p], [], 1, None, 1)[0]

    class Wrong:
        def recover(self, turns, profile, expected):
            return [{"intent": "clarify", "label": None}]

    assert checks.check_round_trip(spec, ["x"], p, StubValidator())[0]
    assert not checks.check_round_trip(spec, ["x"], p, Wrong())[0]


def test_reference_grounding():
    p = profile()
    spec = plan([p], [], 1, None, 1)[0]
    spec.turns[0].result = {"confidence": 0.93, "predicted_label": "low"}
    assert checks.check_reference(spec, [""], "It says low with 0.93.")[0]
    assert checks.check_reference(spec, [""], "It says low with 93%.")[0]
    assert not checks.check_reference(spec, [""], "It says low with 0.5.")[0]


def test_first_json_skips_prose():
    assert first_json('Sure! {"turns": ["a"]} done')["turns"] == ["a"]
    with pytest.raises(ValueError):
        first_json("no json here")
