from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

ROOT = Path(__file__).resolve().parents[1]

SILVER_PATH = ROOT / "data" / "output" / "silver" / "orders"
spark = (SparkSession.builder
        .appName("InvestigateGoldExclusions")\
        .master("local[*]")
        .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")
try:
    df = spark.read.parquet(str(SILVER_PATH))
    delivered_df = df.filter(
        col("order_status")=="delivered"
    )

    excluded_df = delivered_df.filter(
        col("order_delivered_customer_date").isNull()
        | col("order_estimated_delivery_date").isNull()
    )

    print("Total delivered orders: ",delivered_df.count())
    print("Excluded delivered orders: ",excluded_df.count())

    print("excluded orders ---------------")

    excluded_df.select(
        "order_id",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ).show(20,truncate=False)

finally:
    spark.stop()
