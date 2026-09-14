import numpy as np
import pandas as pd
from scipy import stats
from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, StringType, StructField, StructType


def calculate_features(prices: pd.DataFrame) -> pd.DataFrame:
	prices = prices.sort_values("date").copy()
	returns = prices["close"].pct_change()
	prices["return"] = returns
	prices["volatility"] = returns.rolling(window=3).std()

	valid_returns = returns.notna()
	z_scores = np.full(len(prices), np.nan)
	z_scores[valid_returns] = stats.zscore(returns[valid_returns].to_numpy())
	prices["return_z_score"] = z_scores
	return prices


spark = SparkSession.builder.appName("quant-features-example").getOrCreate()

price_rows = [
	("AAPL", "2026-01-01", 100.0),
	("AAPL", "2026-01-02", 101.5),
	("AAPL", "2026-01-03", 100.8),
	("AAPL", "2026-01-04", 103.0),
	("MSFT", "2026-01-01", 200.0),
	("MSFT", "2026-01-02", 201.0),
	("MSFT", "2026-01-03", 199.5),
	("MSFT", "2026-01-04", 202.5),
]

prices = spark.createDataFrame(price_rows, ["symbol", "date", "close"])
result_schema = StructType(
	[
		StructField("symbol", StringType()),
		StructField("date", StringType()),
		StructField("close", DoubleType()),
		StructField("return", DoubleType()),
		StructField("volatility", DoubleType()),
		StructField("return_z_score", DoubleType()),
	]
)

features = prices.groupBy("symbol").applyInPandas(
	calculate_features,
	schema=result_schema,
)
features.orderBy("symbol", "date").show()
spark.stop()