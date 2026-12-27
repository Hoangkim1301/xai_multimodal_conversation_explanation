"""A free, self-contained HTML dashboard for people who do not write SQL."""

import duckdb
import plotly.express as px

from factory_pipeline import config

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Simulated factory: machine health</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1100px}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:right}}
</style></head><body>
<h1>Simulated factory: machine health</h1>
<p>Data: Microsoft Azure Predictive Maintenance (simulated). Latest scored day: {day}.</p>
<h2>Machines to check</h2>
<p>Highest failure probability for the next 24 hours, on the latest scored day.</p>
{risk}
{charts}
</body></html>"""


def build() -> str:
    with duckdb.connect(str(config.WAREHOUSE_PATH), read_only=True) as con:
        risk = con.execute(
            "with latest as (select max(cast(feature_time as date)) as day "
            "from ml.fact_prediction) "
            "select p.machine_id, m.model, m.production_line, "
            "round(max(p.failure_probability), 2) as max_probability "
            "from ml.fact_prediction p join latest l on cast(p.feature_time as date) = l.day "
            "join main_marts.dim_machine m on m.machine_id = p.machine_id and m.is_current "
            "group by all order by max_probability desc, p.machine_id limit 10"
        ).df()
        day = con.execute("select max(cast(feature_time as date)) from ml.fact_prediction")
        day = day.fetchone()[0]
        failures = con.execute(
            "select date_trunc('month', date_day) as month, component, count(*) as failures "
            "from main_marts.fact_failure group by all order by all"
        ).df()
        by_model = con.execute(
            "select model, sum(failure_count) / count(distinct machine_id) as failures "
            "from main_marts.agg_machine_daily group by model order by model"
        ).df()
    figures = [
        px.bar(failures, x="month", y="failures", color="component", title="Failures per month"),
        px.bar(by_model, x="model", y="failures", title="Failures per machine, by model"),
    ]
    charts = "".join(
        figure.to_html(full_html=False, include_plotlyjs=(index == 0))
        for index, figure in enumerate(figures)
    )
    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.EXPORT_DIR / "dashboard.html"
    page = PAGE.format(day=day, risk=risk.to_html(index=False), charts=charts)
    path.write_text(page, encoding="utf-8")
    return str(path)
