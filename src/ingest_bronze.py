import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

HOME_PATH = "data/raw/olist_orders_dataset.csv"
DATA_PATH = "data/output/bronze/orders"

from pyspark.sql import SparkSession
from pyspark.sql.functions import *

spark = (
    SparkSession.builder.appName("Bronze")
    .master("local[*]")
    .getOrCreate()
)

try:
    orders_df = (spark.read
                .option("inferSchema","true")
                .option("header", "true")
                .csv(HOME_PATH)
    )
    print("\n --source schema---")
    orders_df.printSchema()

    print("\n--- Sample source records ---")
    orders_df.show(5, truncate=False)

    source_count = orders_df.count()
    print(f"Source row count: {source_count}")

    bronze_df = (
        orders_df.withColumn("timestamp",current_timestamp())
    )
    bronze_df.write\
        .mode("overwrite")\
        .parquet(DATA_PATH)
    print("\n bronze data saved")

    #verify saved data
    saved_df = spark.read.parquet(DATA_PATH)
    print("\n schema of saved")
    saved_df.printSchema()

    print(f"Bronze row count: {saved_df.count()}")

    print("\n--- Order status di"
          "stribution ---")
    saved_df.groupBy("order_status").count().show()

finally:
    spark.stop()
