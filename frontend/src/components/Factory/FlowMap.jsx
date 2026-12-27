import { useState } from "react";
import { LINKS, stations } from "./flow";
import ModelCode from "./ModelCode";

const COLUMN = 21; // percent of the width from one column to the next
const WIDTH = 16;
const ROW = 104; // pixels
const HEIGHT = 80;

const left = (station) => station.x * COLUMN;
const middle = (station) => station.y * ROW + HEIGHT / 2;

/** An elbow from one station to the next; straight when both are in the same row or column. */
function path(from, to) {
  if (from.x === to.x) return `M ${left(from) + WIDTH / 2} ${from.y * ROW + HEIGHT} V ${to.y * ROW}`;
  const start = left(from) + WIDTH;
  const bend = (start + left(to)) / 2;
  return `M ${start} ${middle(from)} H ${bend} V ${middle(to)} H ${left(to)}`;
}

/** The pipeline as a map. Choosing a station shows what happens there, and its SQL. */
export default function FlowMap({ report, alerts }) {
  const [selected, setSelected] = useState("marts");
  const all = stations(report, alerts);
  const byId = Object.fromEntries(all.map((station) => [station.id, station]));
  const current = byId[selected] ?? all[0];
  const models = report.dbt_models.filter(
    (model) => current.models?.includes(model.name) || (current.layer && model.layer === current.layer),
  );

  return (
    <section>
      <div className="overflow-x-auto p-1">
        <div className="relative min-w-[52rem]" style={{ height: 2 * ROW + HEIGHT }}>
          <svg
            viewBox={`0 0 100 ${2 * ROW + HEIGHT}`}
            preserveAspectRatio="none"
            className="absolute inset-0 size-full"
            aria-hidden="true"
          >
            {LINKS.filter(([from, to]) => byId[from] && byId[to]).map(([from, to]) => (
              <path
                key={`${from}-${to}`} d={path(byId[from], byId[to])} fill="none" strokeWidth="2"
                vectorEffect="non-scaling-stroke" strokeDasharray={to === "snowflake" ? "4 4" : undefined}
                className={
                  from === current.id || to === current.id
                    ? "stroke-blue-600 dark:stroke-blue-400"
                    : "stroke-gray-300 dark:stroke-gray-600"
                }
              />
            ))}
          </svg>
          <div className="absolute top-0 left-0 text-xs leading-5 text-muted-foreground" style={{ width: "75%" }}>
            <p className="max-w-lg">
              Airflow runs these steps one day at a time and retries a failed one. The dashed line is a separate
              cloud run. Choose a station to see what happens there.
            </p>
            <a href={report.airflow_url} target="_blank" rel="noreferrer" className="text-blue-600 hover:underline dark:text-blue-400">
              Open Airflow (local)
            </a>
          </div>
          {all.map((station) => (
            <button
              key={station.id}
              type="button"
              aria-pressed={station.id === current.id}
              onClick={() => setSelected(station.id)}
              className="absolute rounded-lg border-2 border-border bg-card px-3 text-left hover:border-blue-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 aria-pressed:border-blue-600 dark:aria-pressed:border-blue-400"
              style={{ left: `${left(station)}%`, top: station.y * ROW, width: `${WIDTH}%`, height: HEIGHT }}
            >
              <span className="block truncate text-xs font-medium text-muted-foreground">{station.name}</span>
              <span className="block text-lg leading-6 font-semibold text-foreground tabular-nums">{station.value}</span>
              <span className="block truncate text-[11px] text-muted-foreground" title={station.note}>{station.note}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="mt-4 rounded-lg bg-card p-5" aria-live="polite">
        <h3 className="text-base font-semibold text-foreground">{current.name}</h3>
        <div className="mt-2 grid gap-x-8 gap-y-3 text-sm leading-6 md:grid-cols-2">
          <p>{current.text}</p>
          <p className="text-muted-foreground">
            <span className="font-medium text-foreground">Why this way. </span>
            {current.why}
          </p>
        </div>
        {models.length > 0 && <ModelCode key={current.id} models={models} />}
      </div>
    </section>
  );
}
