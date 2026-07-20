# F1 Race Data Analysis with PySpark

A set of PySpark analyses on historical Formula 1 race data, exploring pit
stop performance, driver identity data, driver age, and career podium
history using joins, window functions, and conditional logic.

## Questions explored

1. **Pit stop timing** — average, slowest, and fastest pit stop time per
   driver per race
2. **Pit stops vs. finishing position** — how pit stop time ranks against
   how a driver finished
3. **Data cleaning** — filling in missing driver codes (e.g. `ALO` for
   Alonso) from driver reference names, using a rule-based fallback
4. **Driver age** — the youngest and oldest driver competing in each race
5. **Podium history** — each driver's cumulative wins, 2nd-place, and
   3rd-place finishes going into any given race (using window functions)
6. **Fastest lap** — which driver set the fastest lap in each race

## Data

[Ergast F1 dataset](http://ergast.com/mrd/db/) — also available on Kaggle as
["Formula 1 World Championship (1950-2020)"](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020).
Includes `pit_stops.csv`, `results.csv`, `drivers.csv`, and `races.csv`.

This was originally run against a Databricks Unity Catalog volume; update
`DATA_PATH` at the top of the script to point to wherever you've loaded the
CSVs (Databricks volume, DBFS, or a local path if running outside Databricks
with a local Spark session).

## Approach highlights

- **Driver code inference (Q3):** rather than hardcoding a lookup table,
  I derive a fallback 3-letter code from each driver's reference name,
  handling names with and without underscores (e.g. distinguishing a
  surname from a "jr"/"sr" suffix) — and explicitly note where the rule
  can't fully replicate real-world code assignment (codes aren't globally
  unique; they're only unique among drivers active on the grid at the same
  time).
- **Age calculation (Q4):** age is computed as days between date of birth
  and race date, divided by 365 and rounded to 2 decimal places, to avoid
  false ties between drivers who share a birth year but not an exact date.
- **Cumulative podiums (Q5):** uses a Spark window function
  (`partitionBy` + `orderBy` + `rowsBetween(unboundedPreceding, -1)`) to
  compute each driver's *prior* podium history without collapsing their
  race-by-race rows — the count going into a race reflects everything
  before it, not including it.

## Tools

PySpark · Databricks · window functions · SQL-style joins and aggregations

## Running this

This is written in Databricks notebook format (`# COMMAND ----------` cell
markers), so it opens directly as a notebook if imported into a Databricks
workspace. To run it there:

1. Load the four CSVs into a Databricks volume or DBFS path
2. Update `DATA_PATH` in `src/f1_pitstop_and_driver_analysis.py`
3. Import the file into your workspace (Databricks reads this format
   natively) and run all cells

To run outside Databricks, you'd need a local Spark session and to replace
`display(df)` calls with `df.show()`.

## What I'd explore next

- Whether pit stop time itself predicts finishing position (beyond just
  ranking them side by side)
- Normalizing fastest lap time into a true numeric value for more reliable
  comparison across races
- Extending the podium-history window to compare rolling recent form
  (e.g. last 5 races) against full career history
