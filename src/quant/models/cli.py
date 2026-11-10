"""Train a baseline on a frozen quant dataset contract."""

from __future__ import annotations

import argparse
import json
import sys

from .baseline import train_baseline
from quant.eda.datasets import inspect_dataset_readiness


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit and evaluate an exploratory or validated baseline")
    train.add_argument("--dataset", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--mode", choices=("engineering_demo", "exploratory_unverified", "validated"), required=True)
    train.add_argument("--model", choices=("zero", "persistence", "ridge", "elastic_net"), default="ridge")
    train.add_argument("--train-fraction", type=float,
                       help="Override only when it matches the dataset's frozen development split.")
    train.add_argument("--alpha", type=float, default=1.0)
    train.add_argument("--alpha-grid", type=float, nargs="+",
                       help="Optional candidate penalties selected inside nested chronological folds.")
    train.add_argument("--l1-ratio", type=float, default=0.5,
                        help="Elastic-net L1 share, from 0 (ridge-like) to 1 (lasso-like).")
    train.add_argument("--l1-ratio-grid", type=float, nargs="+",
                       help="Optional elastic-net L1-share candidates selected inside nested folds.")
    train.add_argument("--fee-bps-grid", type=float, nargs="+", default=[0.0, 5.0, 10.0, 20.0],
                       help="Illustrative fee sensitivity per unit turnover; not vendor-calibrated.")
    train.add_argument("--slippage-bps", type=float, default=5.0,
                       help="Illustrative slippage per unit turnover; not an execution estimate.")
    readiness = commands.add_parser("readiness", help="verify dataset integrity and print training blockers")
    readiness.add_argument("--dataset", required=True)
    args = parser.parse_args()
    if args.command == "readiness":
        report = inspect_dataset_readiness(args.dataset)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["validated_training_ready"] else 2
    try:
        card = train_baseline(args.dataset, args.output, model=args.model, mode=args.mode,
                              train_fraction=args.train_fraction, alpha=args.alpha, l1_ratio=args.l1_ratio,
                              alpha_grid=args.alpha_grid, l1_ratio_grid=args.l1_ratio_grid,
                              fee_bps_grid=args.fee_bps_grid, slippage_bps=args.slippage_bps)
    except PermissionError as exc:
        print(json.dumps({
            "status": "BLOCKED", "mode": args.mode,
            "validated_training_ready": False, "trading_ready": False,
            "blockers": [str(exc)],
        }, indent=2, sort_keys=True))
        return 2
    print(json.dumps(card["metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
