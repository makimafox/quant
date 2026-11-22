"""Fold-scoped, exploratory diagnostics for the Phase 9 close-derived features.

This module computes no feature selection and fits no predictive model. Fold
statistics are calculated only on the explicitly supplied validation rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.features.registry import FEATURE_REGISTRY, FEATURE_REGISTRY_VERSION

PERMITTED_FEATURES = tuple(
    sorted(
        name
        for name, definition in FEATURE_REGISTRY.items()
        if definition.required_inputs == ("close",)
        and definition.eligible_for_predictive_screening
        and name
        not in {"weekday_sin", "weekday_cos", "elapsed_calendar_days_since_prior_bar"}
    )
)


def _corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    value = float(np.corrcoef(x, y)[0, 1])
    return value if np.isfinite(value) else None


def _hac_interval(influence: np.ndarray, horizon: int) -> dict[str, Any]:
    """Newey-West interval on correlation influence values (normal approximation).

    Bartlett kernel; lag is max(horizon-1, floor(n**(1/3))). This is a
    conservative descriptive approximation for serial/overlapping observations,
    not an exact small-sample or multiple-testing-valid inferential procedure.
    """
    n = len(influence)
    if n < 5:
        return {
            "standard_error": None,
            "ci95": None,
            "hac_lag": None,
            "effective_sample_size": None,
        }
    centered = influence - influence.mean()
    lag = min(n - 1, max(max(0, horizon - 1), int(np.floor(n ** (1 / 3)))))
    long_run = float(np.dot(centered, centered) / n)
    for k in range(1, lag + 1):
        gamma = float(np.dot(centered[k:], centered[:-k]) / n)
        long_run += 2 * (1 - k / (lag + 1)) * gamma
    variance = max(long_run, 0.0) / n
    se = float(np.sqrt(variance))
    # IC influence is bounded approximately by [-2,2]; clamp CI to correlation range.
    estimate = float(np.mean(influence))
    ess = (
        float(min(n, max(1.0, np.var(influence, ddof=1) / variance)))
        if variance > 0
        else float(n)
    )
    return {
        "standard_error": se,
        "ci95": [max(-1.0, estimate - 1.96 * se), min(1.0, estimate + 1.96 * se)],
        "hac_lag": lag,
        "effective_sample_size": ess,
    }


def _ic_stats(x: pd.Series, y: pd.Series, horizon: int) -> dict[str, Any]:
    pair = pd.concat([x, y], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(pair)
    out: dict[str, Any] = {
        "n": n,
        "pearson_ic": None,
        "rank_ic": None,
        "pearson_uncertainty": None,
        "rank_uncertainty": None,
    }
    if n < 3:
        return out
    xv, yv = pair.iloc[:, 0].to_numpy(float), pair.iloc[:, 1].to_numpy(float)
    for key, xa, ya in (
        ("pearson", xv, yv),
        (
            "rank",
            pd.Series(xv).rank(method="average").to_numpy(),
            pd.Series(yv).rank(method="average").to_numpy(),
        ),
    ):
        r = _corr(xa, ya)
        out[f"{key}_ic" if key == "pearson" else "rank_ic"] = r
        if r is not None:
            # Correlation influence function, centered for HAC variance.
            zx = (xa - xa.mean()) / xa.std(ddof=0)
            zy = (ya - ya.mean()) / ya.std(ddof=0)
            influence = zx * zy - r * (zx * zx + zy * zy) / 2
            out[f"{key}_uncertainty"] = _hac_interval(influence, horizon)
    return out


def diagnose_features(
    data: pd.DataFrame,
    *,
    folds: Mapping[str, Sequence[Any]] | None,
    targets: Mapping[int, str],
    feature_columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return JSON-ready feature diagnostics for explicitly defined validation folds.

    ``folds`` maps a stable fold name to data index labels. Labels must be unique
    and present in ``data``; fold partitions may not overlap. ``targets`` maps
    forecast horizon in observations to a target column. No macro/COT features
    are accepted. Missing/nonfinite feature values remain unfilled.
    """
    if not folds:
        raise ValueError("explicit chronological validation folds are required")
    columns = tuple(feature_columns or PERMITTED_FEATURES)
    if len(set(columns)) != len(columns) or set(columns) - set(PERMITTED_FEATURES):
        raise ValueError(
            "features must be unique members of the permitted close-derived registry"
        )
    if (
        not isinstance(targets, Mapping)
        or not targets
        or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in targets)
    ):
        raise ValueError(
            "targets must map positive integer horizons to target column names"
        )
    required = set(columns) | set(targets.values())
    missing_cols = sorted(required - set(data.columns))
    if missing_cols:
        raise ValueError(f"missing feature/target columns: {missing_cols}")
    if not data.index.is_unique:
        raise ValueError("data index must be unique for fold isolation")

    normalized: dict[str, pd.Index] = {}
    seen: set[Any] = set()
    previous_end = -1
    for name, labels in folds.items():
        idx = pd.Index(labels)
        if len(idx) == 0 or not idx.is_unique:
            raise ValueError(f"fold {name!r} must contain unique, nonempty row labels")
        unknown = idx.difference(data.index)
        if len(unknown):
            raise ValueError(f"fold {name!r} contains labels outside data")
        overlap = seen.intersection(idx.tolist())
        if overlap:
            raise ValueError("validation folds must not overlap")
        positions = data.index.get_indexer(idx)
        if np.any(np.diff(positions) <= 0) or int(positions[0]) <= previous_end:
            raise ValueError(
                "folds must be in strictly chronological, non-overlapping input order"
            )
        previous_end = int(positions[-1])
        seen.update(idx.tolist())
        normalized[str(name)] = idx

    records = []
    hypotheses: list[tuple[dict[str, Any], str, float, bool]] = []
    for feature in columns:
        definition = FEATURE_REGISTRY[feature]
        values = pd.to_numeric(data[feature], errors="coerce")
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        record: dict[str, Any] = {
            "feature_id": feature,
            "formula": definition.formula,
            "horizon": None,
            "lag": definition.lag_offset,
            "observable_at_assumption": definition.availability_assumption,
            "availability_status": definition.known_at_status,
            "availability_evidence": definition.availability_evidence,
            "schema": {
                "present": True,
                "dtype": str(data[feature].dtype),
                "nonmissing": int(values.notna().sum()),
                "missing": int(values.isna().sum()),
                "infinite": int(
                    np.isinf(pd.to_numeric(data[feature], errors="coerce")).sum()
                ),
            },
            "descriptive_full_input": {
                "finite_n": int(len(finite)),
                "median": _num(finite.median()),
                "q01": _num(finite.quantile(0.01)),
                "q99": _num(finite.quantile(0.99)),
            },
            "folds": {},
            "redundancy_by_fold": {},
            "classification": "EXPLORATORY",
        }
        for fold_name, idx in normalized.items():
            raw_x = values.loc[idx]
            x = raw_x.replace([np.inf, -np.inf], np.nan)
            med = x.median()
            mad = (x - med).abs().median()
            robust_z = (
                (x - med).abs() / (1.4826 * mad)
                if pd.notna(mad) and mad > 0
                else pd.Series(np.nan, index=x.index)
            )
            fold = {
                "n": int(len(x)),
                "missing": int(raw_x.isna().sum()),
                "infinite": int(
                    np.isinf(
                        pd.to_numeric(data.loc[idx, feature], errors="coerce")
                    ).sum()
                ),
                "outlier_n_robust_z_gt_3_5": int((robust_z > 3.5).sum()),
                "feature_autocorrelation_lag1": _lag1(x),
            }
            fold["targets"] = {}
            for horizon, target_col in targets.items():
                stats = _ic_stats(
                    x,
                    pd.to_numeric(data.loc[idx, target_col], errors="coerce"),
                    horizon,
                )
                fold["targets"][str(horizon)] = stats
                for metric, uncertainty_key in (
                    ("pearson_ic", "pearson_uncertainty"),
                    ("rank_ic", "rank_uncertainty"),
                ):
                    estimate = stats[metric]
                    unc = stats[uncertainty_key]
                    estimable = bool(
                        estimate is not None
                        and unc
                        and unc["standard_error"] is not None
                        and unc["standard_error"] > 0
                    )
                    if estimable:
                        p = 2 * (
                            1 - NormalDist().cdf(abs(estimate / unc["standard_error"]))
                        )
                        p = min(1.0, p)
                    else:
                        p = 1.0
                    hypotheses.append((stats, metric, p, estimable))
            record["folds"][fold_name] = fold
            record["redundancy_by_fold"][fold_name] = {
                other: _corr_pair(
                    x, pd.to_numeric(data.loc[idx, other], errors="coerce")
                )
                for other in columns
                if other != feature
            }
        records.append(record)
    # Holm correction spans every computed feature x fold x horizon x IC metric.
    ordered = sorted(enumerate(hypotheses), key=lambda item: (item[1][2], item[0]))
    running = 0.0
    adjusted: dict[int, float] = {}
    total = len(ordered)
    for rank, (original, _) in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * ordered[rank][1][2]))
        adjusted[original] = running
    for pos, (stats, metric, p, estimable) in enumerate(hypotheses):
        stats.setdefault("p_values", {})[metric] = p
        stats.setdefault("holm_adjusted_p_values", {})[metric] = adjusted[pos]
        if not estimable:
            stats.setdefault("inference_status", {})[metric] = "UNESTIMABLE_P_EQUALS_1"
    # Summarize sign agreement over validation folds; not a selection rule.
    for record in records:
        horizons = sorted(
            {h for fold in record["folds"].values() for h in fold["targets"]}, key=int
        )
        record["stability"] = {}
        for horizon in horizons:
            vals = [
                fold["targets"][horizon]["pearson_ic"]
                for fold in record["folds"].values()
            ]
            signs = [int(np.sign(v)) for v in vals if v is not None and v != 0]
            record["stability"][horizon] = {
                "pearson_sign_by_fold": [
                    None if v is None else int(np.sign(v)) for v in vals
                ],
                "nonzero_sign_persistence": (
                    max(sum(s == sign for s in signs) for sign in (-1, 1)) / len(signs)
                    if signs
                    else None
                ),
                "folds_with_estimable_ic": len(signs),
                "status": "EXPLORATORY",
            }
    return {
        "classification": "EXPLORATORY",
        "warning": "NOT VALIDATED / NOT FOR TRADING",
        "feature_registry_version": FEATURE_REGISTRY_VERSION,
        "permitted_features": list(PERMITTED_FEATURES),
        "folds": {
            name: {
                "n": len(idx),
                "first_index": _json_scalar(idx[0]),
                "last_index": _json_scalar(idx[-1]),
            }
            for name, idx in normalized.items()
        },
        "uncertainty_method": {
            "method": "Newey-West HAC on correlation influence series with Bartlett weights",
            "lag_rule": "max(horizon-1, floor(n^(1/3))), capped at n-1",
            "interval": "normal-approximation 95% interval, clipped to [-1,1]",
            "multiple_comparison": "Holm adjustment across the frozen full feature x fold x horizon x Pearson/rank IC family; unestimable tests receive p=1. Approximate p-values inherit HAC normal-approximation limitations.",
            "limitations": "Approximate under finite samples; adaptive exploratory folds do not provide independent confirmation.",
        },
        "multiple_testing_family": {
            "definition": "All permitted feature x supplied validation fold x target horizon x Pearson/rank IC hypotheses, frozen before estimability checks.",
            "family_size": len(hypotheses),
            "unavailable_hypotheses_counted_as_p_one": sum(
                not item[3] for item in hypotheses
            ),
        },
        "selected_features": [],
        "features": records,
    }


def _num(v: Any) -> float | None:
    return float(v) if pd.notna(v) and np.isfinite(v) else None


def _json_scalar(v: Any) -> Any:
    return (
        v.isoformat()
        if hasattr(v, "isoformat")
        else v.item()
        if hasattr(v, "item")
        else v
    )


def _lag1(s: pd.Series) -> float | None:
    pair = (
        pd.concat([s, s.shift(1)], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    )
    return _corr(pair.iloc[:, 0].to_numpy(float), pair.iloc[:, 1].to_numpy(float))


def _corr_pair(a: pd.Series, b: pd.Series) -> float | None:
    pair = pd.concat([a, b], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    return _corr(pair.iloc[:, 0].to_numpy(float), pair.iloc[:, 1].to_numpy(float))
