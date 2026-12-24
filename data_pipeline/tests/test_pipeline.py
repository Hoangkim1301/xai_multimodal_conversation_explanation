"""End to end on the invented lake: dbt build, then check the things that matter."""

import duckdb
import pandas as pd
import pytest

from factory_pipeline import cli, config, insights, simulate
from factory_pipeline.features import FEATURES
from tests import fixture_lake


@pytest.fixture()
def warehouse(tmp_path, monkeypatch):
    uri = (tmp_path / "lake").as_posix()
    path = tmp_path / "warehouse.duckdb"
    monkeypatch.setattr(config, "LAKE_URI", uri)
    monkeypatch.setattr(config, "WAREHOUSE_PATH", path)
    monkeypatch.setenv("LAKE_URI", uri)
    monkeypatch.setenv("DUCKDB_PATH", path.as_posix())
    monkeypatch.setenv("DBT_TARGET", "dev")
    return uri, path


def query(path, sql):
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute(sql).df()


def test_duplicates_and_broken_rows_are_handled(warehouse):
    uri, path = warehouse
    fixture_lake.build(uri, days=4)
    cli.dbt("build")
    facts = query(path, "select count(*) as n from main_marts.fact_telemetry")
    rejected = query(path, "select count(*) as n from main_staging.stg_rejected_telemetry")
    assert facts["n"][0] == 4 * 24 * 2
    assert rejected["n"][0] == 1


def test_later_data_does_not_change_past_features(warehouse):
    uri, path = warehouse
    fixture_lake.build(uri, days=4)
    cli.dbt("build")
    sql = (
        "select machine_id, feature_time, " + ", ".join(FEATURES) + " from main_marts.ml_features "
        "where feature_time < '2015-01-04' order by all"
    )
    before = query(path, sql)

    fixture_lake.build(uri, days=7, first_day=4, load_date="2015-01-11")
    cli.dbt("build")  # incremental run

    pd.testing.assert_frame_equal(before, query(path, sql))
    facts = query(path, "select count(*) as n from main_marts.fact_telemetry")
    assert facts["n"][0] == 7 * 24 * 2


def test_machine_change_creates_a_new_version(warehouse):
    uri, path = warehouse
    fixture_lake.build(uri, days=2)
    cli.dbt("build")
    fixture_lake.build(uri, days=3, first_day=2, load_date="2015-01-11")
    changed = fixture_lake.machines_with(line="B", updated_at="2015-01-03", machine=1)
    fixture_lake.lake.write_partition(changed, "machines", "2015-01-11", uri)
    cli.dbt("build")
    versions = query(
        path,
        "select production_line, is_current from main_marts.dim_machine "
        "where machine_id = 1 order by version_number",
    )
    assert versions["production_line"].tolist() == ["A", "B"]
    assert versions["is_current"].tolist() == [False, True]


def test_simulated_arrivals_are_deterministic():
    events = pd.DataFrame({"event_time": pd.date_range("2015-01-01", periods=2000, freq="h")})
    first = simulate.add_arrival(events, seed=1)
    pd.testing.assert_frame_equal(first, simulate.add_arrival(events, seed=1))
    assert len(first) > len(events)  # some rows are sent twice
    assert (first["ingested_at"] > first["event_time"]).all()


def test_agent_queries_hide_what_happened_after_as_of(warehouse):
    uri, path = warehouse
    fixture_lake.build(uri, days=4)
    cli.dbt("build")

    history = insights.get_machine_history(1, days=30, as_of="2015-01-02", warehouse=path)
    assert {event["kind"] for event in history["events"]} == {"error", "maintenance", "failure"}
    assert max(event["event_time"] for event in history["events"]) < "2015-01-03"

    row = insights.get_model_input(1, as_of="2015-01-03", warehouse=path)
    assert list(row["instance"]) == FEATURES
    assert row["feature_time"] <= "2015-01-03 23:59"
    assert row["stored_prediction"] is None
