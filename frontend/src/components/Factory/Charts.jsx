// Columns over time come from the assistant-ui vocabulary (Vocab.jsx). The rest is CSS and SVG:
// the vocabulary has no horizontal bars, no donut and no event marks on a line. Every value is also
// available as text: in a tooltip, a label or the table behind "Show numbers".
import Vocab from "./Vocab";

const SERIES = {
  blue: "bg-blue-600 dark:bg-blue-500",
  amber: "bg-amber-500",
  red: "bg-red-600 dark:bg-red-500",
  gray: "bg-gray-300 dark:bg-gray-600",
};

// Series colors for the vocabulary chart, which reads them from --chart-1, --chart-2, ...
const CHART_COLORS = {
  blue: "rgb(37 99 235)",
  amber: "rgb(245 158 11)",
  red: "rgb(220 38 38)",
};

function Numbers({ rows, labelKey, series }) {
  return (
    <details className="mt-2 text-xs text-muted-foreground">
      <summary className="cursor-pointer">Show numbers</summary>
      <div className="max-h-56 overflow-y-auto">
        <Vocab
          node={{
            $type: "Table",
            sortable: true,
            columns: [{ label: labelKey }, ...series.map((item) => ({ label: item.name, align: "end" }))],
            rows: rows.map((row) => [row[labelKey], ...series.map((item) => row[item.key] ?? 0)]),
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

/** Columns over time. Several `series` ({key, name, color}) are stacked. */
export function ColumnChart({ rows, labelKey, series }) {
  if (rows.length === 0) return <p className="text-xs text-muted-foreground">No data.</p>;
  const colors = Object.fromEntries(
    series.map((item, i) => [`--chart-${i + 1}`, CHART_COLORS[item.color]]),
  );
  return (
    <>
      <Vocab
        style={colors}
        node={{
          $type: "Chart",
          variant: "bar",
          stacked: true,
          showAxis: true,
          showLegend: series.length > 1,
          series: series.map((item) => ({
            label: item.name,
            data: rows.map((row) => ({ label: String(row[labelKey]), value: row[item.key] ?? 0 })),
          })),
        }}
      />
      <Numbers rows={rows} labelKey={labelKey} series={series} />
    </>
  );
}

/**
 * Labelled horizontal bars, for comparing a few categories. The longest bar fills the track unless
 * `total` is given: then each bar is its share of `total`, on a visible track.
 */
export function BarList({ rows, labelKey, valueKey, format = (value) => value, total }) {
  if (rows.length === 0) return <p className="text-xs text-muted-foreground">No data.</p>;
  const max = total ?? Math.max(...rows.map((row) => row[valueKey]), 0);
  return (
    <ul className="space-y-1.5 text-xs">
      {rows.map((row) => (
        <li key={row[labelKey]} className="flex items-center gap-2">
          <span className="w-32 shrink-0 truncate text-muted-foreground" title={row[labelKey]}>
            {row[labelKey]}
          </span>
          <span className={`h-3 flex-1 ${total ? "rounded-r bg-muted" : ""}`} aria-hidden="true">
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

/** Share of one part in a whole. Only for two parts: more are easier to compare as bars. */
export function Donut({ part, rest }) {
  const total = part.value + rest.value;
  if (!total) return <p className="text-xs text-muted-foreground">No data.</p>;
  const share = (100 * part.value) / total;
  return (
    <div className="flex items-center gap-5">
      <svg viewBox="0 0 36 36" className="size-32 shrink-0 -rotate-90" aria-hidden="true">
        <circle cx="18" cy="18" r="15.9155" fill="none" strokeWidth="4" className="stroke-blue-600 dark:stroke-blue-500" />
        <circle
          cx="18" cy="18" r="15.9155" fill="none" strokeWidth="4" className="stroke-amber-500"
          strokeDasharray={`${share} ${100 - share}`}
        />
      </svg>
      <ul className="space-y-2 text-xs">
        {[
          [part, "amber", share],
          [rest, "blue", 100 - share],
        ].map(([item, color, percent]) => (
          <li key={item.name} className="flex items-start gap-2">
            <span className={`mt-1 size-2 rounded-sm ${SERIES[color]}`} aria-hidden="true" />
            <span>
              <span className="font-semibold tabular-nums">{percent.toFixed(0)}%</span>{" "}
              {item.name}
              <span className="text-muted-foreground"> ({item.value})</span>
            </span>
          </li>
        ))}
      </ul>
    </div>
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
