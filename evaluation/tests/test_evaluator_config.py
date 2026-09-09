from pathlib import Path

from simxai_eval.evaluators.command import load_evaluator_specs


def test_example_config_loads_strict_vendor_neutral_specs() -> None:
    specs = load_evaluator_specs(Path("evaluation/config/evaluators.example.yaml"))

    assert set(specs) == {"codex", "opencode"}
    assert specs["codex"].prompt_via == "stdin"
    assert specs["codex"].output_mode == "file"
    assert "--ask-for-approval" not in specs["codex"].command
    assert "--ephemeral" in specs["codex"].command
    assert specs["opencode"].prompt_via == "argument"
    assert "--auto" not in specs["opencode"].command
