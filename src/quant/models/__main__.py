"""Run every forecasting model against the same real OHLCV history."""

import argparse

from quant.data.load import load_ohlcv
from .common import return_metrics
from .finite_difference import finite_difference_cross_validate
from .hmm import hmm_feature_cross_validate
from .monte_carlo import (
	binomial_monte_carlo_cross_validate,
	monte_carlo_feature_cross_validate,
)
from .nadaraya_watson import ohlcv_cross_validate


def main() -> None:
	"""Run each model on one real OHLCV history and print validation metrics."""
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--symbol", default="XAUUSD")
	parser.add_argument("--exchange", default="OANDA")
	parser.add_argument("--timeframe", default="1D", choices=("1D", "1W", "1M", "1m"))
	parser.add_argument("--start", default="2010-01-01")
	parser.add_argument("--end", default="2026-09-16")
	parser.add_argument("--n-bars", type=int, default=500)
	args = parser.parse_args()

	history = load_ohlcv(
		symbol=args.symbol,
		exchange=args.exchange,
		timeframe=args.timeframe,
		start=args.start,
		end=args.end,
		n_bars=args.n_bars,
	)
	print(
		f"Loaded {len(history)} bars for {args.exchange}:{args.symbol} "
		f"({args.timeframe})"
	)
	models = {
		"nadaraya_watson": ohlcv_cross_validate(history, n_splits=3, window=20),
		"hmm": hmm_feature_cross_validate(history, n_splits=3, n_iter=20, window=20),
		"monte_carlo": monte_carlo_feature_cross_validate(
			history, n_splits=3, n_paths=100, n_neighbors=20, window=20
		),
		"binomial_monte_carlo": binomial_monte_carlo_cross_validate(
			history, n_splits=3, n_paths=100, n_neighbors=20, window=20
		),
		"finite_difference": finite_difference_cross_validate(
			history, n_splits=3, window=20
		),
	}
	for name, predictions in models.items():
		metrics = return_metrics(predictions)
		print(
			f"{name}: MAE={predictions['loss'].mean():.6f}, "
			f"hit_ratio={metrics['hit_ratio']:.3%}, "
			f"return_r2={metrics['r2']:.6f}"
		)


if __name__ == "__main__":
	main()
