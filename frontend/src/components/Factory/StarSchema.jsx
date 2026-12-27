import { useState } from "react";
import { count } from "./labels";

const FACTS = ["fact_telemetry", "fact_error", "fact_maintenance", "fact_failure"];
const DIMENSIONS = [["dim_machine", 0], ["dim_date", 72]]; // name, left edge in percent
const KEYS = { machine_key: "joins dim_machine", date_day: "joins dim_date" };
const ROW = 60;
const HEIGHT = 48;
const TOTAL = FACTS.length * ROW - (ROW - HEIGHT);

function TableButton({ table, selected, onSelect, style, fact }) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={() => onSelect(table.name)}
      style={{ ...style, height: HEIGHT }}
      className={`absolute rounded-lg border-2 px-3 text-left hover:border-blue-400 aria-pressed:border-blue-600 dark:aria-pressed:border-blue-400 ${
        fact ? "border-border bg-card" : "border-border bg-blue-50 dark:bg-blue-950/50"
      }`}
    >
      <span className="block truncate text-xs font-medium">{table.name}</span>
      <span className="block text-[11px] text-muted-foreground tabular-nums">{count(table.rows)} rows</span>
    </button>
  );
}

/** Four fact tables between the two dimensions they share. */
export default function StarSchema({ models }) {
  const [selected, setSelected] = useState("fact_telemetry");
  const tables = Object.fromEntries(models.map((model) => [model.name, model]));
  const current = tables[selected];
  const centre = TOTAL / 2;
  return (
    <div className="grid gap-6 lg:grid-cols-[3fr_2fr]">
      <div className="overflow-x-auto p-1">
        <div className="relative min-w-[30rem]" style={{ height: TOTAL }}>
          <svg viewBox={`0 0 100 ${TOTAL}`} preserveAspectRatio="none" className="absolute inset-0 size-full" aria-hidden="true">
            {FACTS.flatMap((fact, i) =>
              [[28, 36], [72, 64]].map(([from, to], side) => (
                <line
                  key={`${fact}-${side}`} x1={from} y1={centre} x2={to} y2={i * ROW + HEIGHT / 2}
                  strokeWidth="1.5" vectorEffect="non-scaling-stroke"
                  className={
                    [fact, DIMENSIONS[side][0]].includes(selected)
                      ? "stroke-blue-600 dark:stroke-blue-400"
                      : "stroke-gray-300 dark:stroke-gray-600"
                  }
                />
              )),
            )}
          </svg>
          {DIMENSIONS.map(([name, x]) => (
            <TableButton
              key={name} table={tables[name]} selected={selected === name} onSelect={setSelected}
              style={{ left: `${x}%`, width: "28%", top: centre - HEIGHT / 2 }}
            />
          ))}
          {FACTS.map((name, i) => (
            <TableButton
              key={name} fact table={tables[name]} selected={selected === name} onSelect={setSelected}
              style={{ left: "36%", width: "28%", top: i * ROW }}
            />
          ))}
        </div>
      </div>
      <div className="text-xs">
        <p className="text-sm font-medium text-foreground">{current.name}</p>
        <p className="mt-0.5 text-muted-foreground">{current.about}</p>
        <ul className="mt-3">
          {current.columns.map((column) => (
            <li key={column.name} className="flex gap-3 border-b border-border py-1 last:border-0">
              <span className={KEYS[column.name] ? "font-medium text-foreground" : ""}>{column.name}</span>
              <span className="ml-auto text-muted-foreground">
                {selected.startsWith("fact") && KEYS[column.name] ? KEYS[column.name] : column.type}
              </span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
