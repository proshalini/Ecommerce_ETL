import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    avg,
    col,
    count,
    current_timestamp,
    datediff,
    round,
    sum as spark_sum,
    when,
)

ROOT = Path(__file__).resolve().parents[1]

SILVER_PATH = ROOT / "data" / "output" / "silver" / "orders"
GOLD_PATH = ROOT / "data" / "output" / "gold" / "delivery_summary"

spark = (
    SparkSession.builder
    .appName("BuildGoldDeliverySummary")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:
    # 1. Read the validated Silver dataset.
    silver_df = spark.read.parquet(str(SILVER_PATH))

    print("Silver row count:", silver_df.count())

    # 2. Keep delivered orders with both actual delivery
    # and estimated delivery timestamps.
    delivered_df = silver_df.filter(
        (col("order_status") == "delivered")
        & col("order_delivered_customer_date").isNotNull()
        & col("order_estimated_delivery_date").isNotNull()
    )

    # 3. Calculate delivery duration and whether delivery was late.
    delivery_df = (
        delivered_df
        .withColumn(
            "delivery_days",
            datediff(
                col("order_delivered_customer_date"),
                col("order_purchase_timestamp"),
            ),
        )
        .withColumn(
            "is_late",
            col("order_delivered_customer_date")
            > col("order_estimated_delivery_date"),
        )
    )

    # 4. Create a business summary.
    total_orders = silver_df.count()

    delivered_orders = delivery_df.count()

    late_orders = delivery_df.filter(
        col("is_late") == True
    ).count()

    summary_df = delivery_df.agg(
        count("*").alias("delivered_orders"),
        spark_sum(
            when(col("is_late"), 1).otherwise(0)
        ).alias("late_delivered_orders"),
        round(avg("delivery_days"), 2).alias(
            "avg_delivery_days"
        ),
    )

    # 5. Add additional business metrics.
    summary_df = (
        summary_df
        .withColumn(
            "total_orders",
            # This is the total across all statuses.
            # It is added as a literal value below.
            col("delivered_orders") * 0 + total_orders,
        )
        .withColumn(
            "late_delivery_percentage",
            round(
                col("late_delivered_orders")
                * 100.0
                / col("delivered_orders"),
                2,
            ),
        )
        .withColumn(
            "non_delivered_orders",
            col("total_orders") - col("delivered_orders"),
        )
        .withColumn(
            "gold_processed_at",
            current_timestamp(),
        )
    )

    # 6. Save the Gold dataset.
    (
        summary_df.write
        .mode("overwrite")
        .parquet(str(GOLD_PATH))
    )

    # 7. Validate the saved result.
    saved_gold_df = spark.read.parquet(str(GOLD_PATH))

    print("\n--- Gold delivery summary ---")
    saved_gold_df.show(truncate=False)

    print("\nGold schema:")
    saved_gold_df.printSchema()

    print("\nGold output path:", GOLD_PATH)

finally:
    spark.stop()