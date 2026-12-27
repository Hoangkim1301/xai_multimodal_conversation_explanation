import { useState } from "react";
import { BarList, LineChart } from "./Charts";
import { getPipeline } from "./factoryApi";
import { count, inputLabel, monthLabel, percent } from "./labels";
import { Section, Status } from "./Panels";
import useFetch from "./useFetch";
import Vocab from "./Vocab";

const SERIES = [
  { key: "model", name: "model", color: "blue" },
  { key: "rule", name: "simple rule", color: "orange" },
];
const AGENT_STEPS = [
  ["Read the question", "“Why is this machine at risk?” arrives with the machine’s current input row."],
  ["Choose a tool", "The language model picks one of the explanation functions. A guard checks the arguments and refuses an invalid call."],
  ["Calculate", "SHAP, LIME or a counterfactual search runs on the real failure model. The language model does not guess the numbers."],
  ["Answer", "The result is put into plain words. The tool call and its output stay visible below the answer."],
];
const DATA_TOOLS = [
  ["list_at_risk_machines", "which machines may fail soon"],
  ["get_machine_history", "errors, repairs and failures of one machine"],
  ["get_sensor_trend", "recent sensor values"],
  ["get_model_input", "the exact row the model scored"],
];

function WalkForward({ result }) {
  const rows = (measure) =>
    result.months.map((month) => ({
      label: monthLabel(month.month),
      model: month.model[measure],
      rule: month.rule[measure],
    }));
  const first = result.months[0];
  return (
    <>
      <div className="grid gap-8 md:grid-cols-2">
        <LineChart title="Recall: share of coming failures that were flagged" rows={rows("recall")} series={SERIES} />
        <LineChart title="Precision: share of flags followed by a failure" rows={rows("precision")} series={SERIES} />
      </div>
      <p className="mt-4 max-w-3xl text-sm leading-6 text-muted-foreground">
        For each month the model was trained again on earlier months only, then tested on that month. In{" "}
        {monthLabel(first.month)} it had seen {count(first.train_rows)} rows and caught {percent(first.model.recall, 0)}.
        The simple rule: {result.rule.charAt(0).toLowerCase() + result.rule.slice(1)}.
      </p>
    </>
  );
}

function Threshold({ model }) {
  const start = Math.max(0, model.thresholds.findIndex((row) => row.threshold === 0.5));
  const [index, setIndex] = useState(start);
  const row = model.thresholds[index];
  return (
    <div className="grid items-center gap-8 md:grid-cols-2">
      <div>
        <label className="block text-sm">
          Flag a machine from <span className="font-semibold tabular-nums">{percent(row.threshold, 0)}</span> probability
          {row.threshold === 0.5 && <span className="text-muted-foreground"> (used now)</span>}
          <input
            type="range" min="0" max={model.thresholds.length - 1} value={index}
            aria-valuetext={percent(row.threshold, 0)}
            onChange={(event) => setIndex(Number(event.target.value))}
            className="mt-3 block w-full accent-blue-600"
          />
        </label>
        <p className="mt-3 text-xs leading-5 text-muted-foreground">
          A lower limit misses fewer failures but sends people to healthy machines. Which mistake costs more is a
          question for maintenance, not for the model. A new limit should be chosen on a separate period, not on this
          test period.
        </p>
      </div>
      <div aria-live="polite">
        <Vocab
          node={{
            $type: "Row",
            gap: 8,
            children: [
              ["Caught", row.caught],
              ["Missed", row.missed],
              ["False alarms", row.false_alarms],
            ].map(([label, value]) => ({ $type: "Fact", label, value: count(value) })),
          }}
        />
      </div>
    </div>
  );
}

/** How good the model is, what it uses, and how the agent explains it. */
export default function ModelPage({ reloads, machine, onAsk, askHint }) {
  const state = useFetch(getPipeline, String(reloads));
  if (!state.data) return <Status state={state} />;
  const { model, walk_forward: walkForward } = state.data;
  if (!model) {
    return <p className="text-sm text-muted-foreground">No scored data with a known outcome yet.</p>;
  }
  return (
    <div className="space-y-6">
      <p className="max-w-3xl text-sm leading-6">
        A random forest estimates whether a machine will have a component failure in the next 24 hours. On{" "}
        {count(model.rows)} later predictions it reached {percent(model.recall)} recall and {percent(model.precision)}{" "}
        precision.{" "}
        <span className="text-muted-foreground">
          Results this good come from simulated data, where errors and sensor shifts announce failures very regularly.
          Real machines will be harder.
        </span>
      </p>
      <Section title="Is it better than a simple rule?">
        {walkForward?.months.length ? (
          <WalkForward result={walkForward} />
        ) : (
          <p className="text-sm text-muted-foreground">
            Not calculated yet. Run `python -m factory_pipeline.cli walk-forward`, then `export`.
          </p>
        )}
      </Section>
      {model.thresholds && (
        <Section title="When to raise an alarm" note={`Predictions from ${model.from} to ${model.to}, one every three hours per machine`}>
          <Threshold model={model} />
        </Section>
      )}
      <div className="grid gap-6 lg:grid-cols-2">
        <Section title="What the model relies on most" note="Share of the total feature importance">
          <BarList
            rows={model.importance.map((row) => ({ ...row, name: inputLabel(row.feature) }))}
            labelKey="name" valueKey="share" whole={1} format={percent}
          />
        </Section>
        <Section title="How the agent explains one prediction">
          <Vocab node={{ $type: "Steps", steps: AGENT_STEPS.map(([title, detail]) => ({ title, detail })) }} />
          {machine && (
            <button
              type="button"
              onClick={() => onAsk?.(machine)}
              disabled={!onAsk}
              className="mt-4 rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 disabled:bg-muted disabled:text-muted-foreground"
            >
              Ask about machine {machine.machine_id}
            </button>
          )}
          {!onAsk && <p className="mt-2 text-[11px] text-muted-foreground">{askHint}</p>}
        </Section>
      </div>
      <Section
        title="Tools for other agents"
        note="An optional MCP server gives any agent four read-only questions to the warehouse. It never writes SQL itself."
      >
        <dl className="grid gap-x-8 gap-y-2 text-xs sm:grid-cols-2">
          {DATA_TOOLS.map(([name, text]) => (
            <div key={name} className="flex flex-wrap gap-x-2">
              <dt className="font-medium text-foreground">{name}</dt>
              <dd className="text-muted-foreground">{text}</dd>
            </div>
          ))}
        </dl>
      </Section>
    </div>
  );
}
