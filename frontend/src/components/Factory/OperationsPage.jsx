import AlertsPanel from "./AlertsPanel";
import { BarList, ColumnChart } from "./Charts";
import { getMaintenance } from "./factoryApi";
import FloorMap from "./FloorMap";
import { count, inputLabel, monthLabel, percent } from "./labels";
import MachineTable from "./MachineTable";
import { Section, Status } from "./Panels";
import useFetch from "./useFetch";
import Vocab, { Badge } from "./Vocab";

const COMPONENT = (name) => name.replace("comp", "Component ");

function MachineToCheck({ machine, signals, onSelect, onAsk, askHint }) {
  return (
    <li className="grid gap-x-8 gap-y-4 rounded-lg bg-card p-5 md:grid-cols-[auto_1fr_auto]">
      <div>
        <h3 className="text-xl font-semibold text-foreground">Machine {machine.machine_id}</h3>
        <p className="text-sm text-muted-foreground">
          Line {machine.production_line}, {machine.machine_model}
        </p>
        <div className="mt-3">
          <Badge tone="danger" value={`${percent(machine.failure_probability, 0)} risk of failure in 24 h`} />
        </div>
      </div>
      <Vocab
        node={{
          $type: "Table",
          columns: [
            { label: "Most unusual values" },
            { label: "This machine", align: "end" },
            { label: "Average machine", align: "end" },
          ],
          rows: (signals ?? []).map((signal) => [inputLabel(signal.input), signal.value, signal.usual]),
        }}
      />
      <div className="flex flex-col items-start gap-2">
        <button
          type="button"
          onClick={() => onAsk?.(machine)}
          disabled={!onAsk}
          className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 disabled:bg-muted disabled:text-muted-foreground"
        >
          Ask the agent why
        </button>
        <button type="button" onClick={() => onSelect(machine)} className="text-xs text-blue-600 hover:underline dark:text-blue-400">
          Show sensor history
        </button>
        {!onAsk && <p className="max-w-48 text-[11px] text-muted-foreground">{askHint}</p>}
      </div>
    </li>
  );
}

/** For the people who look after the machines: what to check now, then what happened before. */
export default function OperationsPage({ data, filters, reloads, onSelect, onAsk, askHint }) {
  const maintenance = useFetch(
    (signal) => getMaintenance(filters, signal),
    `${filters.line}/${filters.days}/${reloads}`,
  );
  const history = maintenance.data;
  const atRisk = data.machines.filter((machine) => machine.prediction === "failure");
  const { kpis } = data;
  const range = filters.days ? `Last ${filters.days} days` : "All data";

  return (
    <div className="space-y-6">
      {atRisk.length === 0 ? (
        <p className="rounded-lg bg-card p-5 text-sm">
          No machine needs a check. The model expects no failure in the next 24 hours.
        </p>
      ) : (
        <ul className="space-y-3">
          {atRisk.map((machine) => (
            <MachineToCheck
              key={machine.machine_id} machine={machine} signals={data.signals?.[machine.machine_id]}
              onSelect={onSelect} onAsk={onAsk} askHint={askHint}
            />
          ))}
        </ul>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <Section title="Shop floor" note={`${kpis.machines} machines. Red: check now. Choose one to see its sensors.`}>
          <FloorMap machines={data.machines} onSelect={onSelect} />
        </Section>
        <AlertsPanel reloads={reloads} />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Section title="Failures per month" note={`${range}: ${count(kpis.failures)} failures, ${count(kpis.errors)} warnings`}>
          <ColumnChart
            rows={data.failures_by_month.map((row) => ({ ...row, label: monthLabel(row.month, row.partial_days) }))}
            series={[{ key: "failures", name: "failures", color: "blue" }]}
          />
        </Section>
        <Section
          title="Parts replaced per month"
          note={`${range}: ${count(kpis.replacements)} parts, ${count(kpis.replacements_after_failure)} of them only after a failure`}
        >
          {history ? (
            <ColumnChart
              rows={history.replacements_by_month.map((row) => ({ ...row, label: monthLabel(row.month, row.partial_days) }))}
              series={[
                { key: "other", name: "without a failure", color: "blue" },
                { key: "after_failure", name: "after a failure", color: "orange" },
              ]}
            />
          ) : (
            <Status state={maintenance} />
          )}
        </Section>
      </div>

      {history && (
        <div className="grid gap-6 lg:grid-cols-2">
          <Section title="Which part fails">
            <BarList
              rows={history.failures_by_component.map((row) => ({ ...row, name: COMPONENT(row.component) }))}
              labelKey="name" valueKey="count"
            />
          </Section>
          <Section title="Older machines fail more often?" note="Average failures per machine, by machine age">
            <BarList
              rows={history.failures_by_age.map((row) => ({ ...row, name: `${row.age} years (${row.machines})` }))}
              labelKey="name" valueKey="per_machine"
            />
          </Section>
        </div>
      )}

      <details>
        <summary className="cursor-pointer text-sm font-medium text-foreground">All machines by risk</summary>
        <div className="mt-3">
          <MachineTable machines={data.machines} onSelect={onSelect} onAsk={onAsk} />
        </div>
      </details>
    </div>
  );
}
