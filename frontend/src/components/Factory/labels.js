export const count = (value) => (value == null ? "-" : value.toLocaleString("en-US"));
export const percent = (value, decimals = 1) => (value == null ? "-" : `${(100 * value).toFixed(decimals)}%`);

const TEST_KINDS = [
  ["not_null_", (table, column) => `${table}: ${column} is never empty`],
  ["unique_", (table, column) => `${table}: ${column} is unique`],
  ["accepted_values_", (table, column) => `${table}: ${column.split("__")[0]} has only known values`],
  ["relationships_", (table, column) => `${table}: every ${column.split("__")[0]} exists in the machine table`],
];

/** Turn the name dbt gives a test into a sentence. `tables` are the dbt model names. */
export function testLabel(name, tables) {
  for (const [prefix, text] of TEST_KINDS) {
    if (!name.startsWith(prefix)) continue;
    const rest = name.slice(prefix.length);
    const table = tables.find((candidate) => rest.startsWith(`${candidate}_`));
    if (table) return text(table, rest.slice(table.length + 1));
  }
  const table = tables.find((candidate) => name.startsWith(`${candidate}_`));
  return table ? `${table}: ${name.slice(table.length + 1).replaceAll("_", " ")}` : name;
}

const COMPONENT = /^days_since_comp(\d)$/;
const ERROR = /^error(\d)_count_24h$/;
const SENSOR = /^(volt|rotate|pressure|vibration)_(mean|std)_(3h|24h)$/;
const SENSOR_NAMES = { volt: "Voltage", rotate: "Rotation", pressure: "Pressure", vibration: "Vibration" };

/** A model input in words: `rotate_mean_24h` becomes "Rotation, 24 h average". */
export function inputLabel(name) {
  let match = name.match(COMPONENT);
  if (match) return `Days since component ${match[1]} was replaced`;
  match = name.match(ERROR);
  if (match) return `Error ${match[1]} count, 24 h`;
  match = name.match(SENSOR);
  if (match) return `${SENSOR_NAMES[match[1]]}, ${match[3].replace("h", " h")} ${match[2] === "mean" ? "average" : "spread"}`;
  return { age_years: "Machine age in years", model: "Machine type" }[name] ?? name;
}

/** "2015-12" with 4 covered days becomes "Dec (4 days)", so a short month is not read as a drop. */
export function monthLabel(month, partialDays) {
  const name = new Date(`${month}-01T00:00:00Z`).toLocaleString("en-US", { month: "short", timeZone: "UTC" });
  return partialDays ? `${name} (${partialDays} ${partialDays === 1 ? "day" : "days"})` : name;
}
