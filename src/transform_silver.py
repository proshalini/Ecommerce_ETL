from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    current_timestamp,
    to_timestamp,
    when,
)

# Resolve project paths independently of the current terminal directory.
ROOT = Path(__file__).resolve().parents[1]

BRONZE_PATH = ROOT / "data" / "output" / "bronze" / "orders"
SILVER_PATH = ROOT / "data" / "output" / "silver" / "orders"

spark = (
    SparkSession.builder
    .appName("TransformSilverOrders")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:
    # 1. Read Bronze data.
    bronze_df = spark.read.parquet(str(BRONZE_PATH))

    print("Bronze row count:", bronze_df.count())

    # 2. Convert timestamp columns to Spark timestamps.
    # This works whether the Bronze columns are strings or timestamps.
    timestamp_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    silver_df = bronze_df

    for column_name in timestamp_columns:
        silver_df = silver_df.withColumn(
            column_name,
            to_timestamp(col(column_name))
        )

    # 3. Remove duplicate orders, keeping one row per order_id.
    # Profiling found no duplicates, so this should not reduce the row count.
    silver_df = silver_df.dropDuplicates(["order_id"])

    # 4. Remove rows missing required business fields.
    # Optional timestamps are deliberately not included here.
    silver_df = silver_df.filter(
        col("order_id").isNotNull()
        & col("customer_id").isNotNull()
        & col("order_status").isNotNull()
        & col("order_purchase_timestamp").isNotNull()
    )

    # 5. Add a useful derived business column.
    silver_df = silver_df.withColumn(
        "is_delivered",
        when(col("order_status") == "delivered", True).otherwise(False)
    )

    # 6. Add processing metadata.
    # The original Bronze timestamp remains available.
    silver_df = silver_df.withColumn(
        "silver_processed_at",
        current_timestamp()
    )

    # 7. Write Silver data.
    (
        silver_df.write
        .mode("overwrite")
        .parquet(str(SILVER_PATH))
    )

    print("\nSilver data written successfully.")

    # 8. Read the output back and validate it.
    saved_df = spark.read.parquet(str(SILVER_PATH))

    print("\n--- Silver schema ---")
    saved_df.printSchema()

    print("\nBronze rows:", bronze_df.count())
    print("Silver rows:", saved_df.count())
    print(
        "Distinct Silver order IDs:",
        saved_df.select("order_id").distinct().count()
    )

    print("\n--- Delivery flag counts ---")
    saved_df.groupBy("is_delivered").count().show()

    print("\n--- Order status counts ---")
    saved_df.groupBy("order_status").count().orderBy("order_status").show()

finally:
    spark.stop()
