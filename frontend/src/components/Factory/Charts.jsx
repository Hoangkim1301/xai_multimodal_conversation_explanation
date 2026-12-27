// Small charts in plain HTML and SVG. Every value is also available as text: as a label, in the
// line above the chart while pointing at it, or in the table behind "Show numbers".
import { useState } from "react";
import { percent } from "./labels";
import Vocab from "./Vocab";

const SERIES = {
  blue: "bg-[#257de0] dark:bg-[#338ced]",
  orange: "bg-[#f47230] dark:bg-[#e76624]",
  amber: "bg-amber-500",
  red: "bg-red-600 dark:bg-red-500",
  gray: "bg-gray-300 dark:bg-gray-600",
};
const STROKES = {
  blue: "stroke-[#257de0] dark:stroke-[#338ced]",
  orange: "stroke-[#f47230] dark:stroke-[#e76624]",
};

function Numbers({ rows, series, format = (value) => value ?? 0 }) {
  return (
    <details className="mt-3 text-xs text-muted-foreground">
      <summary className="cursor-pointer">Show numbers</summary>
      <div className="max-h-56 overflow-y-auto">
        <Vocab
          node={{
            $type: "Table",
            columns: [{ label: "Month" }, ...series.map((item) => ({ label: item.name, align: "end" }))],
            rows: rows.map((row) => [row.label, ...series.map((item) => format(row[item.key]))]),
          }}
        />
      </div>
    </details>
  );
}

export function Legend({ series }) {
  return (
    <ul className="mb-2 flex flex-wrap gap-3 text-[11px] text-muted-foreground">
      {series.map((item) => (
        <li key={item.key} className="flex items-center gap-1.5">
          <span className={`size-2 rounded-sm ${SERIES[item.color]}`} aria-hidden="true" />
          {item.name}
        </li>
      ))}
    </ul>
  );
}

/**
 * Columns over time. Rows carry `label`; several `series` ({key, name, color}) are stacked, the
 * first at the bottom. A row with `partial_days` is drawn paler: its month is not complete.
 */
export function ColumnChart({ rows, series }) {
  if (rows.length === 0) return <p className="text-xs text-muted-foreground">No data in this period.</p>;
  const total = (row) => series.reduce((sum, item) => sum + (row[item.key] ?? 0), 0);
  const max = Math.max(...rows.map(total)) || 1;
  return (
    <>
      {series.length > 1 && <Legend series={series} />}
      <div className="flex gap-2 text-center text-[11px] text-muted-foreground">
        {rows.map((row) => (
          <div
            key={row.month} className="min-w-0 flex-1"
            title={`${row.label}: ${series.map((item) => `${row[item.key] ?? 0} ${item.name}`).join(", ")}`}
          >
            <div className="flex h-40 flex-col justify-end">
              <span className="font-medium text-foreground tabular-nums">{total(row)}</span>
              <div
                className={`mx-auto mt-1 flex w-full max-w-12 flex-col-reverse gap-0.5 overflow-hidden rounded-t ${row.partial_days ? "opacity-50" : ""}`}
                style={{ height: `${(80 * total(row)) / max}%` }}
              >
                {series.map((item) => (
                  <span key={item.key} className={SERIES[item.color]} style={{ flexGrow: row[item.key] ?? 0 }} />
                ))}
              </div>
            </div>
            <div className="mt-1 border-t border-border pt-1">{row.label}</div>
          </div>
        ))}
      </div>
      {series.length > 1 && <Numbers rows={rows} series={series} />}
    </>
  );
}

/** Shares (0 to 1) over time, one line per series. Pointing at a month shows its values. */
export function LineChart({ title, rows, series }) {
  const [active, setActive] = useState(null);
  const x = (i) => (100 * (i + 0.5)) / rows.length;
  const y = (value) => 100 - 100 * value;
  const row = rows[active ?? rows.length - 1];
  return (
    <figure>
      <figcaption className="text-sm font-medium text-foreground">{title}</figcaption>
      <p className="mt-1 flex flex-wrap gap-x-4 text-xs text-muted-foreground">
        <span className="w-8">{row.label}</span>
        {series.map((item) => (
          <span key={item.key} className="flex items-center gap-1.5">
            <span className={`h-0.5 w-3 ${SERIES[item.color]}`} aria-hidden="true" />
            {item.name}
            <span className="font-semibold text-foreground tabular-nums">{percent(row[item.key])}</span>
          </span>
        ))}
      </p>
      <div className="mt-3 flex gap-2 text-[11px] text-muted-foreground">
        <div className="flex h-40 w-8 flex-col justify-between text-right leading-none tabular-nums" aria-hidden="true">
          <span>100%</span>
          <span>50%</span>
          <span>0%</span>
        </div>
        <div className="min-w-0 flex-1">
          <svg
            viewBox="0 0 100 100" preserveAspectRatio="none" className="h-40 w-full overflow-visible"
            aria-hidden="true" onMouseLeave={() => setActive(null)}
          >
            {[0, 50, 100].map((line) => (
              <line key={line} x1="0" x2="100" y1={line} y2={line} vectorEffect="non-scaling-stroke" className="stroke-border" />
            ))}
            {active != null && (
              <line x1={x(active)} x2={x(active)} y1="0" y2="100" vectorEffect="non-scaling-stroke" className="stroke-gray-400" />
            )}
            {series.map((item) => (
              <polyline
                key={item.key} fill="none" strokeWidth="2" vectorEffect="non-scaling-stroke"
                strokeLinejoin="round" className={STROKES[item.color]}
                points={rows
                  .map((r, i) => (r[item.key] == null ? null : `${x(i)},${y(r[item.key])}`))
                  .filter(Boolean)
                  .join(" ")}
              />
            ))}
            {rows.map((r, i) => (
              <rect
                key={r.label} x={x(i) - 50 / rows.length} y="0" width={100 / rows.length} height="100"
                fill="transparent" onMouseEnter={() => setActive(i)}
              />
            ))}
          </svg>
          <div className="mt-1.5 flex text-center" aria-hidden="true">
            {rows.map((r) => (
              <span key={r.label} className="flex-1">{r.label}</span>
            ))}
          </div>
        </div>
      </div>
      <Numbers rows={rows} series={series} format={(value) => percent(value)} />
    </figure>
  );
}

/**
 * Labelled horizontal bars for comparing a few categories. The longest bar fills the width, unless
 * `whole` is given (1 for shares): then a full track means that value.
 */
export function BarList({ rows, labelKey, valueKey, whole, format = (value) => value }) {
  if (rows.length === 0) return <p className="text-xs text-muted-foreground">No data in this period.</p>;
  const max = whole ?? Math.max(...rows.map((row) => row[valueKey]), 0);
  return (
    <ul className="space-y-2 text-xs">
      {rows.map((row) => (
        <li key={row[labelKey]} className="flex items-center gap-3">
          <span className="w-48 shrink-0 truncate" title={row[labelKey]}>
            {row[labelKey]}
          </span>
          <span className={`h-3 flex-1 ${whole ? "rounded-r bg-muted" : ""}`} aria-hidden="true">
            <span
              className={`block h-full rounded-r ${SERIES.blue}`}
              style={{ width: `${max ? (100 * row[valueKey]) / max : 0}%` }}
            />
          </span>
          <span className="w-12 shrink-0 text-right tabular-nums">{format(row[valueKey])}</span>
        </li>
      ))}
    </ul>
  );
}

const MARKS = [
  { key: "failure_count", name: "Failure", color: "red", stroke: "stroke-red-600" },
  { key: "maintenance_count", name: "Maintenance", color: "amber", stroke: "stroke-amber-500" },
  { key: "error_count", name: "Error", color: "gray", stroke: "stroke-gray-400" },
];

/** One sensor per day, with the days that had an error, maintenance or failure marked. */
export function SensorChart({ rows, valueKey }) {
  const values = rows.map((row) => row[valueKey]).filter((value) => value != null);
  if (values.length === 0) return <p className="text-xs text-muted-foreground">No data.</p>;
  const low = Math.min(...values);
  const span = Math.max(...values) - low || 1;
  const x = (index) => (rows.length > 1 ? (600 * index) / (rows.length - 1) : 300);
  const y = (value) => 90 - (80 * (value - low)) / span;
  const points = rows.map((row, i) => (row[valueKey] == null ? "" : `${x(i)},${y(row[valueKey])}`));
  return (
    <>
      <div className="flex justify-between text-[10px] text-muted-foreground">
        <span>max {Math.max(...values)}</span>
        <span>min {low}</span>
      </div>
      <svg viewBox="0 0 600 100" preserveAspectRatio="none" className="h-24 w-full" aria-hidden="true">
        {MARKS.slice()
          .reverse()
          .map((mark) =>
            rows.map((row, i) =>
              row[mark.key] > 0 ? (
                <line
                  key={`${mark.key}-${row.date_day}`}
                  x1={x(i)} x2={x(i)} y1="0" y2="100" strokeWidth="2"
                  vectorEffect="non-scaling-stroke" className={mark.stroke}
                />
              ) : null,
            ),
          )}
        <polyline
          points={points.filter(Boolean).join(" ")} fill="none" strokeWidth="1.5"
          vectorEffect="non-scaling-stroke" className="stroke-blue-600 dark:stroke-blue-400"
        />
        {rows.map((row, i) => (
          <rect key={row.date_day} x={x(i) - 300 / rows.length} y="0" width={600 / rows.length} height="100" fill="transparent">
            <title>
              {`${row.date_day}: ${row[valueKey] ?? "no value"}` +
                MARKS.filter((m) => row[m.key] > 0)
                  .map((m) => `, ${row[m.key]} ${m.name.toLowerCase()}`)
                  .join("")}
            </title>
          </rect>
        ))}
      </svg>
    </>
  );
}

export { MARKS };
