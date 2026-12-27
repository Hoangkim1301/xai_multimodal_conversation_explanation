import { getAlerts, getPipeline } from "./factoryApi";
import FlowMap from "./FlowMap";
import { count, testLabel } from "./labels";
import { Section, Status } from "./Panels";
import StarSchema from "./StarSchema";
import useFetch from "./useFetch";
import Vocab, { Badge } from "./Vocab";

const number = { kind: "number", decimals: 0 };

function MachineHistory({ machine }) {
  const { machine_id: id, versions } = machine;
  const readings = versions.reduce((sum, version) => sum + version.readings, 0);
  return (
    <div className="grid gap-6 md:grid-cols-2">
      <Vocab
        node={{
          $type: "Timeline",
          items: versions.map((version) => ({
            time: version.from ? `From ${version.from}` : `Until ${version.to}`,
            title: `Line ${version.line}${version.to ? "" : ", current"}`,
            detail: `${count(version.readings)} readings`,
          })),
        }}
      />
      <div className="text-sm leading-6">
        <p>
          Machine {id} changed production line. Overwriting the old line would have moved its whole past to line{" "}
          {versions.at(-1).line} and made last year’s report wrong, so the table keeps both versions.
        </p>
        <p className="mt-2 text-muted-foreground">
          Joining only on the machine number would match every reading with all {versions.length} versions:{" "}
          {count(readings * versions.length)} rows instead of {count(readings)}. Facts therefore carry the key of the
          version that was valid at the time.
        </p>
      </div>
    </div>
  );
}

function Quality({ report }) {
  const tables = report.dbt_models.map((model) => model.name);
  return (
    <div className="grid gap-8 lg:grid-cols-2">
      <div>
        <Vocab
          node={{
            $type: "Table",
            columns: [
              { label: "Source" },
              ...["Arrived", "Broken", "Repeated", "Loaded"].map((label) => ({ label, align: "end", format: number })),
            ],
            rows: report.sources.map((row) => [row.table, row.arrived, row.rejected, row.duplicates, row.loaded]),
          }}
        />
        <p className="mt-2 text-xs text-muted-foreground">
          Every row is accounted for: arrived, minus broken, minus repeated, equals loaded.
        </p>
      </div>
      {report.checks.length === 0 ? (
        <p className="text-sm text-muted-foreground">No test results yet. Run `dbt build` through the pipeline CLI.</p>
      ) : (
        <ul className="space-y-1.5 text-xs">
          {report.checks.map((check) => (
            <li key={check.name} className="flex items-center gap-2" title={check.name}>
              <Badge
                value={check.status === "pass" ? "passed" : check.status}
                tone={check.status === "pass" ? "success" : "danger"}
              />
              <span>{testLabel(check.name, tables)}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Warehouses({ report }) {
  const local = Object.fromEntries(report.dbt_models.map((model) => [model.name, model.rows]));
  const { rows, run_on: runOn, note } = report.snowflake;
  return (
    <div className="grid gap-6 md:grid-cols-2">
      <Vocab
        node={{
          $type: "Table",
          columns: [
            { label: "Table" },
            { label: "DuckDB, last run", align: "end", format: number },
            { label: `Snowflake, ${runOn}`, align: "end", format: number },
          ],
          rows: Object.entries(rows).map(([name, value]) => [name, local[name], value]),
        }}
      />
      <p className="text-sm leading-6 text-muted-foreground">{note}</p>
    </div>
  );
}

/** How the data gets from the machines to the people and models that use it. */
export default function PlatformPage({ reloads }) {
  const state = useFetch(getPipeline, String(reloads));
  const alerts = useFetch(getAlerts, String(reloads));
  const report = state.data;
  if (!report) return <Status state={state} />;
  if (!report.dbt_models) {
    return <Status state={{ error: "This report is from an older version. Run `python -m factory_pipeline.cli export` in data_pipeline/." }} />;
  }
  return (
    <div className="space-y-6">
      <FlowMap report={report} alerts={alerts.data} />
      <Section title="Data model" note="Choose a table to see its columns and what one row means.">
        <StarSchema models={report.dbt_models} />
      </Section>
      {report.machine_versions.slice(0, 1).map((machine) => (
        <Section key={machine.machine_id} title="A machine moves, its history stays">
          <MachineHistory machine={machine} />
        </Section>
      ))}
      <Section title="Data quality" note={`Report written ${report.generated_at}`}>
        <Quality report={report} />
      </Section>
      {report.snowflake && (
        <Section title="Same project, two warehouses">
          <Warehouses report={report} />
        </Section>
      )}
    </div>
  );
}
