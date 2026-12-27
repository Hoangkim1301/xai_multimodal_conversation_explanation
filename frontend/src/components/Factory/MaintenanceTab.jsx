import { BarList, ColumnChart, Donut } from "./Charts";
import { getMaintenance } from "./factoryApi";
import { Panel, Status } from "./Panels";
import useFetch from "./useFetch";

const COMPONENT_NAMES = { comp1: "Component 1", comp2: "Component 2", comp3: "Component 3", comp4: "Component 4" };

export default function MaintenanceTab({ filters, reloads }) {
  const state = useFetch(
    (signal) => getMaintenance(filters, signal),
    `${filters.line}/${filters.days}/${reloads}`,
  );
  const data = state.data;
  if (!data) return <Status state={state} />;
  return (
    <div className="grid gap-3 md:grid-cols-2">
      <Panel title="Why parts were replaced" note="A replacement recorded together with a failure of that part, or without one">
        <Donut
          part={{ name: "after a failure", value: data.replacements.after_failure }}
          rest={{ name: "without a failure", value: data.replacements.other }}
        />
      </Panel>
      <Panel title="Replacements per month">
        <ColumnChart
          rows={data.replacements_by_month}
          labelKey="month"
          series={[
            { key: "after_failure", name: "after a failure", color: "amber" },
            { key: "other", name: "without a failure", color: "blue" },
          ]}
        />
      </Panel>
      <Panel title="Failures by component">
        <BarList
          rows={data.failures_by_component.map((r) => ({ ...r, name: COMPONENT_NAMES[r.component] ?? r.component }))}
          labelKey="name"
          valueKey="count"
        />
      </Panel>
      <Panel title="Error codes" note="Errors are warnings; the machine keeps running">
        <BarList rows={data.errors_by_type} labelKey="error_id" valueKey="count" />
      </Panel>
      <Panel title="Failures per machine by age" note="Machine age in years">
        <BarList
          rows={data.failures_by_age.map((r) => ({ ...r, name: `${r.age} years (${r.machines})` }))}
          labelKey="name"
          valueKey="per_machine"
        />
      </Panel>
    </div>
  );
}
