import { count } from "./labels.js";

/**
 * The stations of the pipeline map. `x` and `y` are grid cells; `text` says what happens there and
 * `why` the decision behind it. Every number comes from the report of the last run.
 */
export function stations(report, alerts) {
  const rows = Object.fromEntries(report.dbt_models.map((model) => [model.name, model.rows]));
  const total = (key) => report.sources.reduce((sum, source) => sum + source[key], 0);
  const passed = report.checks.filter((check) => check.status === "pass").length;
  return [
    {
      id: "mysql", x: 0, y: 1, name: "MySQL", value: `${report.sources.length + 2} tables`, note: "machines write here",
      text: "The operational database. Machines add sensor readings, errors, repairs and failures all day, and a log table stores each event as a JSON document.",
      why: "It is built for many small writes. Reports never query it directly, so a heavy analysis cannot slow production down.",
    },
    {
      id: "lake", x: 1, y: 1, name: "Data lake", value: count(total("arrived")), note: "rows in Parquet files",
      text: "An unchanged copy of everything that arrived, one folder per arrival date.",
      why: `${count(total("late"))} rows arrived a day or more after they were measured. Folders by arrival date mean a daily run reads only what is new, and a bad transformation can always be repeated from here.`,
    },
    {
      id: "staging", x: 2, y: 1, name: "Staging", value: count(total("loaded")), note: "clean rows, by dbt", layer: "staging",
      text: `Removes ${count(total("duplicates"))} repeated rows, sets broken readings aside and turns the JSON log into columns.`,
      why: "When the same reading arrives twice, the latest arrival wins. Running it again gives the same result.",
    },
    {
      id: "marts", x: 3, y: 1, name: "Star schema", value: `${passed} of ${report.checks.length}`, note: "data tests passed", layer: "marts",
      text: "Facts (what happened, when) around two dimensions (which machine, which day). Built by dbt in dependency order, tested after every build.",
      why: "The largest table loads incrementally: only rows from the last two arrival days are deleted and inserted again, so late data is included without rebuilding the year.",
    },
    {
      id: "rejected", x: 2, y: 2, name: "Set aside", value: count(rows.stg_rejected_telemetry), note: "broken readings", models: ["stg_rejected_telemetry"],
      text: "Readings with a negative or missing rotation speed.",
      why: "The run continues, but nothing disappears silently: every rejected row stays in its own table with a reason.",
    },
    report.snowflake && {
      id: "snowflake", x: 3, y: 2, name: "Snowflake", value: count(report.snowflake.rows.fact_telemetry), note: "the same readings",
      text: `The same dbt project also ran on Snowflake on ${report.snowflake.run_on}: ${report.snowflake.result}.`,
      why: "Daily runs use DuckDB, which is free and local. Running on Snowflake shows that the models do not depend on one warehouse.",
    },
    {
      id: "bi", x: 4, y: 0, name: "BI export", value: count(rows.agg_machine_daily), note: "rows, one flat table", models: ["agg_machine_daily"],
      text: "One row per machine and day with sensors, errors, repairs and failures. Written as Parquet, which Power BI opens directly.",
      why: "Colleagues without SQL can build their own report from a single table, with no joins to get wrong.",
    },
    {
      id: "model", x: 4, y: 1, name: "Failure model", value: count(report.warehouse.predictions), note: "stored predictions", models: ["ml_features"],
      text: `Once a day, scores every machine for each three-hour step, from ${count(rows.ml_features)} prepared feature rows.`,
      why: "Features only use data up to the moment of the prediction and the label only looks after it. Mixing the two would make the model look better than it is.",
    },
    {
      id: "alerts", x: 4, y: 2, name: "RabbitMQ alerts", value: count(alerts?.total), note: alerts?.consumer_alive ? "consumer running" : "consumer stopped",
      text: "When a machine is flagged, a message goes to a queue and a separate service records it.",
      why: "The alert is saved in the same transaction as the prediction, so it survives a broker outage. A message delivered twice is recorded once, and an unreadable one goes to a dead-letter queue.",
    },
  ].filter(Boolean);
}

export const LINKS = [
  ["mysql", "lake"], ["lake", "staging"], ["staging", "marts"], ["staging", "rejected"],
  ["marts", "snowflake"], ["marts", "bi"], ["marts", "model"], ["model", "alerts"],
];
