import { getPipeline } from "./factoryApi";
import { Panel, Stat, Status } from "./Panels";
import useFetch from "./useFetch";
import Vocab from "./Vocab";

const count = (value) => value.toLocaleString("en-US");

const SOURCE_COLUMNS = [
  ["arrived", "Arrived"],
  ["rejected", "Rejected"],
  ["duplicates", "Duplicates"],
  ["late", "Late"],
  ["loaded", "Loaded"],
];

export default function PipelineTab({ reloads }) {
  const state = useFetch(getPipeline, String(reloads));
  const report = state.data;
  if (!report) return <Status state={state} />;

  const sum = (key) => report.sources.reduce((total, row) => total + row[key], 0);
  const passed = report.checks.filter((check) => check.status === "pass").length;
  const move = report.machine_moves[report.machine_moves.length - 1];
  const solved = [
    ["Late data", `${count(sum("late"))} rows arrived a day or more late.`, "The lake is partitioned by arrival date, and the fact table looks back two days."],
    ["Duplicate sends", `${count(sum("duplicates"))} repeated rows removed.`, "Staging keeps the latest arrival for each machine and time."],
    ["Broken readings", `${count(sum("rejected"))} readings with negative rotation.`, "They are set aside in their own table, not silently deleted."],
    [
      "Machines that move",
      move ? `Machine ${move.machine_id} moved from line ${move.from_line} to ${move.to_line} on ${move.at}.` : "No machine has moved yet.",
      "The machine table keeps every version (slowly changing dimension, type 2).",
    ],
  ];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
        <span>Last run: {report.generated_at}</span>
        <span>Daily batch, not a live stream.</span>
        <a href={report.airflow_url} target="_blank" rel="noreferrer" className="ml-auto text-blue-600 hover:underline dark:text-blue-400">
          Open Airflow ↗
        </a>
      </div>
      <Panel title="From MySQL to predictions">
        <Vocab
          node={{
            $type: "Steps",
            steps: [
              { title: `Arrived in the lake: ${count(sum("arrived"))}`, detail: "Rows copied from MySQL to Parquet files" },
              { title: `Cleaned by dbt: ${count(sum("loaded"))}`, detail: "Rows loaded into the star schema" },
              { title: `Tested: ${report.checks.length ? `${passed} of ${report.checks.length}` : "no results"}`, detail: "dbt data tests passed" },
              { title: `Features: ${count(report.warehouse.feature_rows)}`, detail: "Model inputs, one per machine every 3 hours" },
              { title: `Scored: ${count(report.warehouse.predictions)}`, detail: "Stored predictions" },
            ],
          }}
        />
      </Panel>
      <div className="grid gap-3 sm:grid-cols-4">
        {solved.map(([title, evidence, how]) => (
          <Stat key={title} label={title} value={<span className="block text-sm leading-5">{evidence}</span>} note={how} />
        ))}
      </div>
      <Panel title="Rows per source table">
        <Vocab
          node={{
            $type: "Table",
            sortable: true,
            columns: [
              { label: "Table" },
              ...SOURCE_COLUMNS.map(([, label]) => ({ label, align: "end", format: { kind: "number", decimals: 0 } })),
            ],
            rows: report.sources.map((row) => [row.table, ...SOURCE_COLUMNS.map(([key]) => row[key])]),
          }}
        />
        <p className="mt-2 text-[11px] text-muted-foreground">Loaded = arrived − rejected − duplicates.</p>
      </Panel>
      <Panel title="Data tests">
        {report.checks.length === 0 ? (
          <p className="text-xs text-muted-foreground">No test results. Run `dbt build` through the pipeline CLI.</p>
        ) : (
          <ul className="grid gap-1 text-xs md:grid-cols-2">
            {report.checks.map((check) => (
              <li key={check.name} className="flex gap-2" title={check.name}>
                <span className={check.status === "pass" ? "text-green-600 dark:text-green-400" : "font-semibold text-red-600"}>
                  {check.status === "pass" ? "✓ pass" : `✕ ${check.status}`}
                </span>
                <span className="truncate text-muted-foreground">{check.name}</span>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </div>
  );
}
