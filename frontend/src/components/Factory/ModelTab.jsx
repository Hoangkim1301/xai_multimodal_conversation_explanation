import { BarList, ColumnChart } from "./Charts";
import { getPipeline } from "./factoryApi";
import { Panel, Stat, Status } from "./Panels";
import useFetch from "./useFetch";

const percent = (value) => (value == null ? "-" : `${(100 * value).toFixed(1)}%`);

export default function ModelTab({ reloads }) {
  const state = useFetch(getPipeline, String(reloads));
  if (!state.data) return <Status state={state} />;
  const model = state.data.model;
  if (!model) {
    return <p className="text-sm text-muted-foreground">No scored data with a known outcome yet.</p>;
  }
  const { caught, missed, false_alarms: falseAlarms } = model.outcomes;
  return (
    <div className="space-y-4">
      <p className="text-xs text-muted-foreground">
        Model {model.version}, checked on {model.rows.toLocaleString("en-US")} predictions from {model.from} to{" "}
        {model.to}, a period it was not trained on. One prediction covers one machine and the next 24 hours.
      </p>
      <p className="rounded-xl border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200">
        The scores are this high because the data is simulated: errors and sensor shifts announce failures very
        regularly. Real machine data will not behave like this.
      </p>
      <div className="grid gap-3 sm:grid-cols-4">
        <Stat label="Recall" value={percent(model.recall)} note="of coming failures were flagged" />
        <Stat label="Precision" value={percent(model.precision)} note="of flags were followed by a failure" />
        <Stat label="Missed failures" value={missed} note={`${caught} caught`} alert={missed > 0} />
        <Stat label="False alarms" value={falseAlarms} note="flagged, no failure followed" />
      </div>
      <Panel title="Outcomes per week">
        <ColumnChart
          rows={model.by_week}
          labelKey="week"
          series={[
            { key: "caught", name: "caught", color: "blue" },
            { key: "missed", name: "missed", color: "red" },
            { key: "false_alarms", name: "false alarm", color: "amber" },
          ]}
        />
      </Panel>
      <Panel title="What the model relies on most" note="Share of the random forest's feature importance. For one machine, use Ask why.">
        <BarList rows={model.importance} labelKey="feature" valueKey="share" format={percent} total={1} />
      </Panel>
    </div>
  );
}
