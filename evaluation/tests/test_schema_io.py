import json
from pathlib import Path

import pytest
from simxai_eval.contracts import Difficulty
from simxai_eval.schema_io import export_schemas, load_scenario, load_suite

FIXTURE = Path(__file__).parent / "fixtures" / "valid_scenario.yaml"


def test_load_scenario_parses_a_valid_authored_contract() -> None:
    scenario = load_scenario(FIXTURE)

    assert scenario.id == "tabular-prediction-001"
    assert scenario.difficulty is Difficulty.BASIC


def test_load_scenario_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "schema_version: 1\nid: bad\nunknown: true\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown"):
        load_scenario(path)


def test_load_suite_rejects_duplicate_scenario_ids(tmp_path: Path) -> None:
    path = tmp_path / "duplicate-suite.yaml"
    path.write_text(
        "schema_version: 1\nname: smoke\nscenario_ids:\n  - case-1\n  - case-1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate"):
        load_suite(path)


def test_committed_schemas_match_generated_contracts(tmp_path: Path) -> None:
    generated = export_schemas(tmp_path)

    assert [path.name for path in generated] == [
        "case-artifact.schema.json",
        "run-index.schema.json",
        "scenario.schema.json",
        "semantic-evaluation.schema.json",
        "summary.schema.json",
        "trace-event.schema.json",
    ]
    for path in generated:
        committed = Path("evaluation/schemas") / path.name
        assert json.loads(committed.read_text(encoding="utf-8")) == json.loads(
            path.read_text(encoding="utf-8")
        )


def test_find_scenario_path_resolves_by_id_not_file_name(tmp_path: Path) -> None:
    from simxai_eval.schema_io import find_scenario_path

    (tmp_path / "001-renamed.yaml").write_text(
        FIXTURE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    scenario_id = load_scenario(FIXTURE).id

    assert find_scenario_path(tmp_path, scenario_id).name == "001-renamed.yaml"
    with pytest.raises(ValueError, match="No scenario"):
        find_scenario_path(tmp_path, "missing-999")
