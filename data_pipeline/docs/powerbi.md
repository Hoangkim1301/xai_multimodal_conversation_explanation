# Power BI report

The report is a Power BI **project** in `powerbi/`: text files for the data model (TMDL) and the
pages (PBIR), so changes can be reviewed in Git. The files were written by an AI agent, checked against
Microsoft's JSON schemas, then opened, refreshed and saved in Power BI Desktop (December 2026).

![Overview](screenshots/powerbi-overview.png)

![Warning signs](screenshots/powerbi-warning-signs.png)

![Risk](screenshots/powerbi-risk.png)

![Machine](screenshots/powerbi-machine.png)

![Data quality](screenshots/powerbi-data-quality.png)

## Pages

| Page | Question it answers |
|---|---|
| Overview | Which machines need a check now, and where do machines fail most? |
| Warning signs | What changes on a machine before it fails? |
| Risk | Which machines are next, and can the prediction be trusted? |
| Machine | What happened on one machine? |
| Data quality | Can the numbers be trusted? |

- Hover over a square in the machine map for a small summary. Right-click it, or a row on the Risk page,
  and choose Drill through to open the Machine page.
- The production line and machine type filters apply to Overview, Warning signs and Risk together.
- "Now" is the latest reading in the sample data, 4 December 2015 at 21:00.
- Status: **Check now** means a predicted failure, **Watch** an error in the last 48 hours, **OK** neither,
  **No data** no prediction at the latest reading.
- Titles such as "1 machine needs a check now" are measures, so they follow the filters.
- The machine map sorts the machines of a line by number. It is not the real layout of a factory.
- Drill through from the map uses the current machine version, so machine 7 shows only its days on
  line B. Select machine 7 on the Machine page for its full history.

## Open it

1. `python -m factory_pipeline.cli export` writes the data to `data/export/`.
2. `python powerbi/open_report.py` copies the project to `data/powerbi/`, fills in the export folder
   and opens Power BI Desktop (free, Windows).
3. Press **Refresh now**. A project holds no data until the first refresh.

- The script overwrites the copy. To keep a change made in Desktop, save it, then copy the changed
  files back to `powerbi/`, but not `.pbi/`, and restore the placeholder path in `expressions.tmdl`.
- Do not commit a `.pbix` or `cache.abf`: both contain the dataset.

## Data model

| From (one) | To (many) |
|---|---|
| `dim_machine[machine_key]` | `machine_key` in the three facts, `agg_machine_daily` and `fact_prediction` |
| `dim_date[date_day]` | `date_day` in the three facts, `agg_machine_daily` and `fact_prediction` |

- Never relate by `machine_id`: machine 7 has two versions, so the column is not unique.
- Visuals take lines, types and dates from the dimensions. The same columns in the facts are hidden.
- `dim_date` only has days with data, so it has gaps and is not marked as a date table.
- `fact_prediction` has no `machine_key` in the export. A calculated column finds the machine version that
  was valid at the reading.
- `sensor` and `failure_window` are small helper tables for chart axes, without relationships.
- `pipeline_sources` stands alone. It reads the row counts from `pipeline_report.json`.
- All measures are in `_Measures`, each with a description.

## Check the numbers

Without filters, data until 4 December 2015:

| Measure | Expected |
|---|---|
| Failures / Errors / Replacements | 707 / 3,626 / 3,070 |
| Failures on line A / B / C / D | 164 / 184 / 149 / 210 |
| Machines on line A / B / C / D, and in total | 25 / 26 / 25 / 25, and 100 |
| Complete days % | 99.6% (33,668 of 33,800) |
| Failures announced % (error in the 48 hours before) | 97.9% |
| Failures warned before by the model, since October | 123 of 123 |
| False alarms | 7 of 938 predicted failures |
| Machines to check / to watch | 1 (machine 30) / 16 |

- The lines add up to 101 machines because machine 7 moved from D to B and counts once on each.
- The model results are this good because the sample data is simulated. Real machines give weaker signals.
- Replacements start in June 2014, everything else in January 2015.
- 193 failures on line B means the old `agg_machine_daily` or a relationship by `machine_id`.

## Self-service guide for non-developers

- Start from `agg_machine_daily`: one row per machine and day. In a flat export, `production_line` is
  the line the machine was on that day.
- "Failure" means a component failure event, not an error. Errors do not stop the machine.
- Where a number comes from: `python -m factory_pipeline.cli dbt docs generate`, then
  `... dbt docs serve` and open the lineage graph.
