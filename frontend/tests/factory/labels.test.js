import { test } from "node:test";
import assert from "node:assert/strict";
import { inputLabel, monthLabel, testLabel } from "../../src/components/Factory/labels.js";

test("dbt test names become sentences, unknown ones stay as they are", () => {
  const tables = ["dim_machine", "fact_telemetry"];
  assert.equal(testLabel("unique_dim_machine_machine_key", tables), "dim_machine: machine_key is unique");
  assert.equal(
    testLabel("accepted_values_dim_machine_production_line__A__B__C__D", tables),
    "dim_machine: production_line has only known values",
  );
  assert.equal(testLabel("fact_telemetry_one_row_per_hour", tables), "fact_telemetry: one row per hour");
  assert.equal(testLabel("something_else", tables), "something_else");
});

test("model inputs and incomplete months are readable", () => {
  assert.equal(inputLabel("rotate_mean_24h"), "Rotation, 24 h average");
  assert.equal(inputLabel("error2_count_24h"), "Error 2 count, 24 h");
  assert.equal(inputLabel("days_since_comp4"), "Days since component 4 was replaced");
  assert.equal(inputLabel("new_input"), "new_input");
  assert.equal(monthLabel("2015-12", 4), "Dec (4 days)");
  assert.equal(monthLabel("2015-11", null), "Nov");
});
