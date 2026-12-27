"""Factory dashboard routes over a tiny invented export."""

import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src.config.settings import settings
from src.factory.api import router

pytest.importorskip("pyarrow")


@pytest.fixture()
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.fixture()
def export(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "factory_data_dir", str(tmp_path))
    when = datetime(2015, 12, 3, 21)
    tables = {
        "machine_input": pd.DataFrame(
            {
                "machine_id": [1, 2],
                "feature_time": [when, when],
                "prediction": ["no_failure", "failure"],
                "failure_probability": [0.1, 0.9],
                "model_version": ["v1", "v1"],
                "model": ["model1", "model2"],
                "volt_mean_3h": [170.12345, float("nan")],
            }
        ),
        "dim_machine": pd.DataFrame(
            {
                "machine_id": [1, 2],
                "production_line": ["A", "B"],
                "is_current": [True, True],
                "age_years": [3, 12],
            }
        ),
        "fact_failure": pd.DataFrame(
            {
                "machine_id": [2, 2],
                "event_time": [datetime(2015, 1, 5), datetime(2015, 12, 1)],
                "component": ["comp1", "comp2"],
            }
        ),
        "fact_maintenance": pd.DataFrame(
            {
                "machine_id": [2, 1],
                "event_time": [datetime(2015, 12, 1), datetime(2015, 11, 20)],
                "component": ["comp2", "comp3"],
            }
        ),
        "fact_error": pd.DataFrame(
            {"machine_id": [2], "event_time": [datetime(2015, 12, 2)], "error_id": ["error1"]}
        ),
        "agg_machine_daily": pd.DataFrame(
            {
                "machine_id": [1, 2],
                "date_day": [date(2015, 12, 1), date(2015, 12, 1)],
                "model": ["model1", "model2"],
                "avg_volt": [170.0, 180.0],
                "avg_rotate": [450.0, 440.0],
                "avg_pressure": [100.0, 101.0],
                "avg_vibration": [40.0, 41.0],
                "error_count": [0, 2],
                "maintenance_count": [0, 1],
                "failure_count": [0, 2],
            }
        ),
    }
    for name, frame in tables.items():
        frame.to_parquet(tmp_path / f"{name}.parquet")
    return tmp_path


def test_overview_ranks_machines_and_counts_recent_failures(client, export):
    body = client.get("/factory/overview").json()
    assert body["data_until"] == "2015-12-03 21:00:00"
    assert body["kpis"] == {
        "machines": 2,
        "at_risk": 1,
        "failures": 1,
        "errors": 1,
        "replacements": 2,
        "replacements_after_failure": 1,
    }
    assert body["lines"] == ["A", "B"]
    assert [m["machine_id"] for m in body["machines"]] == [2, 1]
    assert body["machines"][0]["instance"] == {"model": "model2", "volt_mean_3h": None}
    assert body["machines"][1]["instance"]["volt_mean_3h"] == 170.123
    # The data ends on 3 December, so this month is marked as incomplete.
    assert body["failures_by_month"] == [{"month": "2015-12", "failures": 1, "partial_days": 3}]
    # Only the flagged machine; volt_mean_3h has a single value, so it cannot be compared.
    assert body["signals"] == {"2": []}


def test_line_and_range_filters(client, export):
    everything = client.get("/factory/overview?days=0").json()
    assert everything["kpis"]["failures"] == 2
    line_a = client.get("/factory/overview?line=A").json()
    assert [m["machine_id"] for m in line_a["machines"]] == [1]
    assert line_a["kpis"]["failures"] == 0
    assert line_a["lines"] == ["A", "B"]
    assert client.get("/factory/overview?days=-1").status_code == 422


def test_maintenance_separates_replacements_after_a_failure(client, export):
    body = client.get("/factory/maintenance").json()
    assert body["replacements"] == {"total": 2, "after_failure": 1, "other": 1}
    assert body["replacements_by_month"] == [
        {"month": "2015-11", "after_failure": 0, "other": 1, "partial_days": None},
        {"month": "2015-12", "after_failure": 1, "other": 0, "partial_days": 3},
    ]
    assert body["failures_by_component"] == [{"component": "comp2", "count": 1}]
    assert body["errors_by_type"] == [{"error_id": "error1", "count": 1}]
    assert body["failures_by_age"] == [
        {"age": "0-5", "machines": 1, "per_machine": 0.0},
        {"age": "11-15", "machines": 1, "per_machine": 1.0},
    ]


def test_pipeline_report_is_passed_through(client, export):
    assert client.get("/factory/pipeline").status_code == 503
    (export / "pipeline_report.json").write_text('{"checks": []}', encoding="utf-8")
    assert client.get("/factory/pipeline").json() == {"checks": []}


def test_history_of_one_machine(client, export):
    body = client.get("/factory/machines/2/history").json()
    assert body["days"][0]["date_day"] == "2015-12-01"
    assert body["days"][0]["error_count"] == 2
    assert client.get("/factory/machines/99/history").status_code == 404


def test_missing_export_says_what_to_run(client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "factory_data_dir", str(tmp_path))
    response = client.get("/factory/overview")
    assert response.status_code == 503
    assert "factory_pipeline.cli export" in response.json()["detail"]


def test_alerts_report_the_consumer_and_what_is_waiting(client, export):
    empty = client.get("/factory/alerts").json()
    assert (empty["consumer_alive"], empty["alerts"], empty["outbox"]) == (False, [], None)

    status = {"queue": {"waiting": 2, "dead": 1}, "total": 1, "alerts": [{"machine_id": 2}]}
    now = datetime.now(timezone.utc)
    for updated, alive in ((now, True), (now - timedelta(minutes=5), False)):
        (export / "alerts.json").write_text(
            json.dumps({**status, "updated_at": updated.isoformat()}), encoding="utf-8"
        )
        body = client.get("/factory/alerts").json()
        assert body["consumer_alive"] is alive
        assert body["queue"] == {"waiting": 2, "dead": 1}
        assert body["alerts"] == [{"machine_id": 2}]


def test_signals_name_the_inputs_that_differ_most(client, export):
    rows = pd.DataFrame(
        {
            "machine_id": [1, 2, 3],
            "feature_time": [datetime(2015, 12, 3, 21)] * 3,
            "prediction": ["no_failure", "failure", "no_failure"],
            "failure_probability": [0.1, 0.9, 0.1],
            "model_version": ["v1"] * 3,
            "model": ["model1"] * 3,
            "error1_count_24h": [0.0, 2.0, 0.0],
            "age_years": [3, 3, 3],
        }
    )
    rows.to_parquet(export / "machine_input.parquet")
    assert client.get("/factory/overview").json()["signals"] == {
        "2": [{"input": "error1_count_24h", "value": 2.0, "usual": 0.7}]
    }
