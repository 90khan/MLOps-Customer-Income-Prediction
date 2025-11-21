from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip
import os

builder = (
    SparkSession.builder.appName("FeatureStore")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
)

spark = configure_spark_with_delta_pip(builder).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.csv("data/customers.csv", header=True, inferSchema=True)
df.createOrReplaceTempView("customers")

features = spark.sql("""
SELECT
  yas,
  kredi_skoru,
  harcama_orani,
  CASE WHEN medeni_durum = 'Evli' THEN 1 ELSE 0 END AS medeni_durum_encoded,
  gelir
FROM customers
""")

os.makedirs("feature_store", exist_ok=True)
features.write.format("delta").mode("overwrite").save("feature_store/customers_features")
print("✅ Features stored at feature_store/customers_features")
