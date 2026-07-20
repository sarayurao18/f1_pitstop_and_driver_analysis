# Databricks notebook source
# MAGIC %md
# MAGIC # F1 Race Data Analysis: Pit Stops, Driver Age, and Podium History
# MAGIC
# MAGIC **Author:** Sarayu Rao
# MAGIC
# MAGIC A set of PySpark analyses on historical Formula 1 race data (pit stops,
# MAGIC race results, drivers, and races), exploring:
# MAGIC 1. Pit stop timing by driver and race
# MAGIC 2. How pit stop time relates to finishing position
# MAGIC 3. Filling in missing driver codes from driver reference names
# MAGIC 4. Youngest/oldest driver competing in each race
# MAGIC 5. Cumulative podium history for each driver, race over race
# MAGIC 6. Fastest lap time and driver for each race
# MAGIC
# MAGIC Data: the [Ergast F1 dataset](http://ergast.com/mrd/db/) (also available on
# MAGIC Kaggle as "Formula 1 World Championship 1950-2020"). This notebook was
# MAGIC originally run against a Databricks Unity Catalog volume
# MAGIC (`/Volumes/gr5069/raw/f1_data/`); update the file paths below to point to
# MAGIC wherever you've loaded the CSVs (a Databricks volume, DBFS, or a local
# MAGIC `data/` folder).

# COMMAND ----------

from pyspark.sql.functions import (
    col, round, avg, upper, substring, when, length, floor,
    datediff, current_date, max, min, sum,
)
import pyspark.sql.functions as F
from pyspark.sql import Window

DATA_PATH = "/Volumes/gr5069/raw/f1_data"  # update this to match your environment

# COMMAND ----------

# MAGIC %md
# MAGIC ## Q1: Average, slowest, and fastest pit stop time per driver per race
# MAGIC
# MAGIC I use the pit stops dataset and group by both `raceId` and `driverId` to
# MAGIC calculate each driver's average pit stop time (in milliseconds). I then
# MAGIC compute the slowest and fastest pit stop for each race separately.

# COMMAND ----------

# Load pit stop data
df_pitstops = spark.read.csv(f"{DATA_PATH}/pit_stops.csv", header=True)
display(df_pitstops)

# COMMAND ----------

# Cast relevant columns from strings to integers
df_pitstops = df_pitstops.withColumns({
    "raceId": col("raceId").cast("int"),
    "driverId": col("driverId").cast("int"),
    "stop": col("stop").cast("int"),
    "lap": col("lap").cast("int"),
    "milliseconds": col("milliseconds").cast("int"),
})

# COMMAND ----------

# Average pit stop time for each driver, in each race
df_avg_pit = (
    df_pitstops
    .groupBy("raceId", "driverId")
    .agg(avg("milliseconds").alias("avg_pit_ms"))
    .orderBy("raceId")
)
display(df_avg_pit)

# COMMAND ----------

# Slowest and fastest pit stop in each race
df_max_pit = df_pitstops.groupBy("raceId").agg(max("milliseconds").alias("slowest_pit_ms"))
df_min_pit = df_pitstops.groupBy("raceId").agg(min("milliseconds").alias("fastest_pit_ms"))

df_max_min_pit = df_max_pit.join(df_min_pit, on="raceId")
display(df_max_min_pit)

# COMMAND ----------

# MAGIC %md
# MAGIC **Explanation:** After loading the pit stop dataset, I cast the columns
# MAGIC I need from strings to integers with `.cast()`. Grouping by both `raceId`
# MAGIC and `driverId` and taking `avg("milliseconds")` gives the average pit stop
# MAGIC time for each driver within each race. For the slowest/fastest pit stop
# MAGIC per race, I build two separate aggregations (`max` and `min` grouped by
# MAGIC `raceId` alone) and join them together on `raceId` into one table.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Q2: Rank average pit stop time by finishing position
# MAGIC
# MAGIC I reuse the average-pit-stop dataset from Q1 and join it against each
# MAGIC driver's finishing position for that race, then sort each race by
# MAGIC finishing position. I use `positionOrder` rather than `position` because
# MAGIC it still assigns a rank to drivers who didn't finish the race.

# COMMAND ----------

# Load race results
df_results = spark.read.csv(f"{DATA_PATH}/results.csv", header=True)
display(df_results)

# COMMAND ----------

# Cast relevant columns from strings to integers
df_results = df_results.withColumns({
    "raceId": col("raceId").cast("int"),
    "driverId": col("driverId").cast("int"),
    "resultId": col("resultId").cast("int"),
    "positionOrder": col("positionOrder").cast("int"),
})

# COMMAND ----------

# Join average pit stop times with each driver's finishing position, then sort within each race
df_race_results = df_results.select("raceId", "driverId", "positionOrder")
df_sorted_pit = df_avg_pit.join(df_race_results, on=["raceId", "driverId"])
df_sorted_pit = df_sorted_pit.orderBy("raceId", "positionOrder")
display(df_sorted_pit)

# COMMAND ----------

# MAGIC %md
# MAGIC **Explanation:** After loading the results dataset and casting the
# MAGIC columns I need, I select `raceId`, `driverId`, and `positionOrder` from
# MAGIC results and join it onto the average pit stop dataset from Q1, matching
# MAGIC on both `raceId` and `driverId` so each row lines up to the correct
# MAGIC driver-race pair. Sorting by `raceId` then `positionOrder` orders drivers
# MAGIC within each race by how they finished.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Q3: Fill in missing driver codes
# MAGIC
# MAGIC Some drivers in the `drivers` dataset are missing a 3-letter code (shown
# MAGIC as the literal string `"\N"`, not a real null). My logic for generating a
# MAGIC code from `driverRef`:
# MAGIC - If `driverRef` has no underscore, take the first 3 characters and
# MAGIC   capitalize them.
# MAGIC - If it has an underscore, and the part *after* the underscore is fewer
# MAGIC   than 3 characters (usually a suffix like "jr" or "sr" rather than a
# MAGIC   surname), use the first 3 characters *before* the underscore instead.
# MAGIC - Otherwise, take the first 3 characters *after* the underscore.
# MAGIC
# MAGIC Some generated codes will collide with each other. That's expected: real
# MAGIC F1 driver codes aren't purely mechanical — they're only unique among
# MAGIC drivers active on the grid at the same time, and collisions are resolved
# MAGIC by teams requesting a custom code, which isn't something a simple rule can
# MAGIC reproduce.

# COMMAND ----------

# Load drivers dataset
df_drivers = spark.read.csv(f"{DATA_PATH}/drivers.csv", header=True)
display(df_drivers)

# COMMAND ----------

# Confirm "\N" is a literal string placeholder, not an actual null
print(df_drivers.filter(col("code") == "\\N").count())
print(df_drivers.filter(col("code").isNull()).count())

# COMMAND ----------

# Build a fallback driver code from driverRef using the rules above
driver_code = (
    when(
        ~col("driverRef").contains("_"),
        F.upper(substring("driverRef", 1, 3)),
    )
    .when(
        col("driverRef").contains("_") & (length(F.substring_index("driverRef", "_", -1)) < 3),
        F.upper(substring(F.substring_index("driverRef", "_", 1), 1, 3)),
    )
    .otherwise(
        F.upper(substring(F.substring_index("driverRef", "_", -1), 1, 3))
    )
)

# Fill in the code only where it's missing ("\N"); leave existing codes untouched
df_drivers = df_drivers.withColumn(
    "code",
    when(col("code") == "\\N", driver_code).otherwise(col("code")),
)

display(df_drivers)

# COMMAND ----------

# MAGIC %md
# MAGIC **Explanation:** After loading the drivers dataset, I confirm `"\N"` is a
# MAGIC string placeholder rather than a real null. To build `driver_code`, I use
# MAGIC `when()`/`otherwise()` to apply the three rules above: `~col(...).contains("_")`
# MAGIC checks for the *absence* of an underscore; `substring_index("driverRef", "_", -1)`
# MAGIC grabs everything after the last underscore, and `length(...) < 3` checks
# MAGIC whether that suffix looks like "jr"/"sr" rather than a surname. I then use
# MAGIC `withColumn` with a second `when()` to only overwrite `code` where it was
# MAGIC originally `"\N"`, leaving real codes untouched.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Q4: Youngest and oldest driver in each race
# MAGIC
# MAGIC I compute each driver's age at the time of each race by joining driver
# MAGIC birthdates and race dates, then taking the day difference and converting
# MAGIC to years. I define **age** as `(race date − date of birth) / 365`, rounded
# MAGIC to 2 decimal places (rounding avoids false ties between drivers who share
# MAGIC a birth year but not a birth date). I then find the oldest and youngest
# MAGIC age per race and join back to get the corresponding driver's identity.

# COMMAND ----------

# Attach each driver's date of birth and name to the results table
df_results = (
    df_drivers.select("driverId", "dob", "forename", "surname")
    .join(df_results, on=["driverId"])
)
display(df_results)

# COMMAND ----------

# Load races dataset
df_races = spark.read.csv(f"{DATA_PATH}/races.csv", header=True)
display(df_races)

# COMMAND ----------

# Attach each race's date to the results table
df_results = df_races.select("raceId", "date").join(df_results, on=["raceId"])
display(df_results)

# COMMAND ----------

# Age = (race date - date of birth) in years, rounded to 2 decimal places
df_results = df_results.withColumn("age", round(datediff(col("date"), col("dob")) / 365, 2))
display(df_results)

# COMMAND ----------

# Oldest/youngest age per race
df_ages = df_results.groupBy("raceId").agg(
    max("age").alias("oldest_age"),
    min("age").alias("youngest_age"),
)

# Join back to results to identify the oldest driver for each race
df_oldest = (
    df_ages.join(
        df_results,
        (df_ages.raceId == df_results.raceId) & (df_ages.oldest_age == df_results.age),
    )
    .select(
        df_ages.raceId, "oldest_age",
        df_results.driverId.alias("oldest_driverId"),
        df_results.forename.alias("oldest_driverName"),
        df_results.surname.alias("oldest_driverSurname"),
    )
)

# Join back to results to identify the youngest driver for each race
df_youngest = (
    df_ages.join(
        df_results,
        (df_ages.raceId == df_results.raceId) & (df_ages.youngest_age == df_results.age),
    )
    .select(
        df_ages.raceId, "youngest_age",
        df_results.driverId.alias("youngest_driverId"),
        df_results.forename.alias("youngest_driverName"),
        df_results.surname.alias("youngest_driverSurname"),
    )
)

# Combine into a single table with both oldest and youngest per race
df_old_young_race = df_oldest.join(df_youngest, on="raceId")
display(df_old_young_race)

# COMMAND ----------

# MAGIC %md
# MAGIC **Explanation:** I select `driverId`, `dob`, `forename`, and `surname`
# MAGIC from the drivers table and join on `driverId` in the results table, then
# MAGIC load in the races dataset to attach each race's `date`. With both a
# MAGIC driver's date of birth and the race date on the same row, `datediff`
# MAGIC gives the age in days, which I convert to years and round to 2 decimal
# MAGIC places (this avoids spurious ties from drivers sharing a birth year but
# MAGIC not an exact birth date). I group by `raceId` and use `.agg()` with `max`
# MAGIC and `min` to get the oldest/youngest age per race, then join that back to
# MAGIC the full results table twice — once matching on the oldest age, once on
# MAGIC the youngest — to recover each driver's identity, and combine both into
# MAGIC one table.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Q5: Cumulative podium count per driver, going into each race
# MAGIC
# MAGIC For each driver, at each race, I calculate the *cumulative* number of 1st,
# MAGIC 2nd, and 3rd place finishes from all of that driver's **previous** races
# MAGIC (not including the current one). This uses a window function so that each
# MAGIC driver's row-by-row race history stays intact rather than collapsing into
# MAGIC a single aggregated row.

# COMMAND ----------

# Window: for each driver, ordered by race date, looking only at rows strictly before the current one
w = Window.partitionBy("driverId").orderBy("date").rowsBetween(Window.unboundedPreceding, -1)

# Cumulative count of 1st/2nd/3rd place finishes prior to each race
df_podiums = (
    df_results
    .withColumn("cum_wins", sum(when(col("positionOrder") == 1, 1).otherwise(0)).over(w))
    .withColumn("cum_2nd", sum(when(col("positionOrder") == 2, 1).otherwise(0)).over(w))
    .withColumn("cum_3rd", sum(when(col("positionOrder") == 3, 1).otherwise(0)).over(w))
)
display(df_podiums)

# COMMAND ----------

# MAGIC %md
# MAGIC **Explanation:** `Window.partitionBy("driverId")` groups rows by driver
# MAGIC without collapsing them into one row per group. `.orderBy("date")` orders
# MAGIC each driver's races chronologically, and
# MAGIC `.rowsBetween(Window.unboundedPreceding, -1)` restricts the aggregation to
# MAGIC everything *before* the current row — so for any given race, the running
# MAGIC total reflects the driver's history up to (but not including) that race.
# MAGIC The three `when(...).otherwise(0)` expressions create a 1/0 flag for each
# MAGIC finishing position, and `sum(...).over(w)` accumulates that flag across
# MAGIC the window to produce a running count.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Q6: Fastest lap and driver for each race
# MAGIC
# MAGIC Using logic similar to Q4, I find the fastest lap time recorded in each
# MAGIC race, then join back to identify which driver set it.
# MAGIC
# MAGIC **Note:** `fastestLapTime` is stored as a formatted string (e.g.
# MAGIC `"1:23.456"`), so `min()` here relies on that string sorting lexically in
# MAGIC the same order as the actual lap times. That holds for this dataset's
# MAGIC consistent minute:second.millisecond format, but it's worth flagging as an
# MAGIC assumption rather than treating it as a numeric minimum.

# COMMAND ----------

# Fastest lap time recorded in each race (excluding missing values)
df_fastest_lap = (
    df_results
    .filter(col("fastestLapTime") != "\\N")
    .groupBy("raceId")
    .agg(min("fastestLapTime").alias("fastestLap"))
)

# Join back to results to identify the driver who set that lap time
df_fastest_driver = (
    df_fastest_lap.join(
        df_results,
        (df_results.raceId == df_fastest_lap.raceId) & (df_results.fastestLapTime == df_fastest_lap.fastestLap),
    )
    .select(
        df_fastest_lap.raceId, df_fastest_lap.fastestLap,
        df_results.driverId.alias("fastest_driverId"),
        df_results.forename.alias("fastest_driverName"),
        df_results.surname.alias("fastest_driverSurname"),
    )
)
display(df_fastest_driver)

# COMMAND ----------

# MAGIC %md
# MAGIC **Explanation:** I filter out the `"\N"` placeholder values from
# MAGIC `fastestLapTime`, group by `raceId`, and take the `min()` lap time per
# MAGIC race. I then join that back to the full results table, matching on both
# MAGIC `raceId` and `fastestLapTime`, and select the driver's ID and name to
# MAGIC identify who set the fastest lap in each race.
