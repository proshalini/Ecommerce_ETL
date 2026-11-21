import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when

ROOT = os.path.abspath(os.getcwd())
BRONZE_PATH = os.path.join('data','output','bronze','orders')

spark = (
    SparkSession.builder
    .appName("ProfileBronze")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:
    df = spark.read.parquet(BRONZE_PATH)

    print("Total rows:", df.count())
    print("Distinct order IDs:", df.select("order_id").distinct().count())

    print("\n--- Null counts ---")
    df.select([
        count(when(col(c).isNull(), c)).alias(c)
        for c in df.columns
    ]).show(truncate=False)

    print("\n--- Order statuses ---")
    df.groupBy("order_status").count().orderBy("order_status").show()

    print("\n--- Duplicate order IDs ---")
    df.groupBy("order_id").count() \
        .filter(col("count") > 1) \
        .show(20, truncate=False)

finally:
    spark.stop()

