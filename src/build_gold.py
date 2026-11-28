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
    # 1. Read the validated Silver dataset
    silver_df = spark.read.parquet(str(SILVER_PATH))

    #2 define business conditions
    is_delivered = col("order_status") == "delivered"

    is_missing_delivery_date = (
        is_delivered 
        & col("order_delivered_customer_date").isNull()
    )

    is_eligible = (
        is_delivered
        & col("order_delivered_customer_date").isNotNull()
        & col("order_estimated_delivery_date").isNotNull()     
    )

    is_late = (
        is_eligible
        &(
            col("order_delivered_customer_date")
            > col("order_estimated_delivery_date")
        )
    )

    # 3 calculate all business metrics together
    summary_df = silver_df.agg(
        count("*").alias("total_orders"),

        count(
            when(is_delivered,1)
        ).alias("total_delivered_orders"),

        count(
            when(~is_delivered,1)
        ).alias("not_delivered_orders"),

        count(
            when(is_missing_delivery_date, 1)
        ).alias("missing_delivered_orders"),

        count(
            when(is_eligible,1)
        ).alias("eligible_delivered_orders"),

        count(
            when(is_late,1)
        ).alias("late_delivered_orders"),

        round(
            avg(
                when(
                    is_eligible,
                    datediff(
                        col("order_delivered_customer_date"),
                        col("order_purchase_timestamp")
                    )
                )
            ),
            2
        ).alias("avg_delivery_days")
    )

    # 4 calculate derived metrics
    summary_df = (
        summary_df
        .withColumn(
            "late_delivery_percentage",
            when(
                col("eligible_delivered_orders")>0,
                round(
                    col("late_delivered_orders")*100.0
                    / col("eligible_delivered_orders"),
                    2
                )
            )
        )

        .withColumn(
            "gold_processed_at",
            current_timestamp()
        )
    )

    # Inspect the execution plan
    summary_df.explain()

    # 5 write gold data
    (
        summary_df.write
        .mode("overwrite")
        .parquet(str(GOLD_PATH))
    )

    # 6 validate saved data
    saved_gold_df = spark.read.parquet(str(GOLD_PATH))

    print("\n---Gold delivery summary---")
    saved_gold_df.show(truncate=False)

    print("\n----Gold schema-----")
    saved_gold_df.printSchema()

    print("\nGold output path:",GOLD_PATH)

finally:
    spark.stop()