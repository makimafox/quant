"""Command line interface for frozen-family feature screening."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from quant.eda.validation.screening import screen_feature_family


def _horizon_spec(value: str) -> tuple[int, str, str]:
    try:
        horizon_text, target_column, end_column = value.split(":", 2)
        horizon = int(horizon_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(
            "horizon must be H:TARGET_COLUMN:LABEL_END_COLUMN"
        ) from exc
    if horizon < 1 or not target_column or not end_column:
        raise argparse.ArgumentTypeError(
            "horizon must be positive and column names non-empty"
        )
    return horizon, target_column, end_column


def _dataset_spec(value: str) -> tuple[int, Path]:
    try:
        horizon_text, path = value.split("=", 1)
        horizon = int(horizon_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(
            "validated dataset must be HORIZON=PATH"
        ) from exc
    if horizon < 1 or not path:
        raise argparse.ArgumentTypeError(
            "validated dataset needs a positive horizon and path"
        )
    return horizon, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV containing features, target(s), and timing metadata",
    )
    parser.add_argument("--decision-time-column", default="decision_time")
    parser.add_argument(
        "--feature-columns",
        nargs="+",
        help="Explicit frozen feature order; default uses remaining numeric columns",
    )
    parser.add_argument(
        "--horizon",
        type=_horizon_spec,
        action="append",
        required=True,
        metavar="H:TARGET:LABEL_END",
        help="Repeat for every frozen horizon",
    )
    parser.add_argument(
        "--family-id",
        required=True,
        help="Immutable identifier for the prespecified hypothesis family",
    )
    parser.add_argument(
        "--mode",
        choices=("engineering_demo", "verified_development"),
        default="engineering_demo",
    )
    parser.add_argument(
        "--validated-dataset",
        type=_dataset_spec,
        action="append",
        default=[],
        metavar="HORIZON=PATH",
        help="Evidence-validated dataset contract; required for verified development",
    )
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--min-train-fraction", type=float, default=0.5)
    parser.add_argument("--embargo-observations", type=int, default=0)
    parser.add_argument("--negative-control-shift", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSON output path; existing files are never overwritten",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input file does not exist: {args.input}")
    frame = pd.read_csv(args.input)
    specs = args.horizon
    horizons = [spec[0] for spec in specs]
    if len(horizons) != len(set(horizons)):
        parser.error("horizons must be unique within the frozen family")
    required = {args.decision_time_column}
    for _, target_column, end_column in specs:
        required.update((target_column, end_column))
    missing = sorted(required.difference(frame.columns))
    if missing:
        parser.error(f"input is missing required columns: {missing}")
    excluded = required
    feature_columns = args.feature_columns or [
        name
        for name in frame.columns
        if name not in excluded and pd.api.types.is_numeric_dtype(frame[name].dtype)
    ]
    missing_features = sorted(set(feature_columns).difference(frame.columns))
    if missing_features or not feature_columns:
        parser.error(f"invalid or empty feature column list: {missing_features}")
    features = frame.loc[:, feature_columns]
    targets = {h: frame[target].astype(float) for h, target, _ in specs}
    label_ends = {h: frame[end].tolist() for h, _, end in specs}
    validated_dirs = dict(args.validated_dataset)
    if len(validated_dirs) != len(args.validated_dataset):
        parser.error("validated dataset horizons must be unique")

    try:
        result = screen_feature_family(
            features,
            targets,
            frame[args.decision_time_column].tolist(),
            label_ends,
            family_id=args.family_id,
            mode=args.mode,
            validated_dataset_dirs=validated_dirs or None,
            n_splits=args.n_splits,
            min_train_fraction=args.min_train_fraction,
            embargo_observations=args.embargo_observations,
            negative_control_shift=args.negative_control_shift,
        )
    except (ValueError, PermissionError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except FileExistsError:
        parser.error(f"refusing to overwrite existing output: {args.output}")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "family_id": args.family_id,
                "feature_hypotheses": result["n_hypotheses_frozen"],
                "baseline_family_id": f"{args.family_id}:naive-baseline-comparisons-v1",
                "baseline_comparison_hypotheses": result[
                    "n_baseline_hypotheses_frozen"
                ],
                "mode": args.mode,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
