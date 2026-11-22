"""Command-line entry point for the reproducible financial EDA pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys

from quant.eda.forward import (
    create_precommit_protocol,
    forward_collection_status,
    verify_precommit_protocol,
    write_precommit_protocol_once,
)
from quant.eda.pipeline import (
    EDAConfig,
    run_eda,
    run_eda_horizons,
    run_precommitted_holdout_eda,
)


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _portable_path(path: Path | None) -> str | None:
    if path is None:
        return None
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


def _reference_bundle(run_directories: list[Path]) -> dict[str, object]:
    """Bind protocol hashes to completed, checksummed development run artifacts."""
    if not run_directories:
        raise ValueError(
            "at least one completed --forward-reference-runs directory is required"
        )
    entries = []
    for run_dir in run_directories:
        manifest_path = run_dir / "manifest.json"
        catalog_path = run_dir / "feature_catalog.json"
        if not manifest_path.is_file() or not catalog_path.is_file():
            raise ValueError(
                f"reference run is missing manifest.json or feature_catalog.json: {run_dir}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        catalog_sha = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
        inventoried = {
            item.get("path"): item for item in manifest.get("output_inventory", [])
        }
        if inventoried.get("feature_catalog.json", {}).get("sha256") != catalog_sha:
            raise ValueError(
                f"reference feature catalog checksum does not match its manifest: {run_dir}"
            )
        entries.append(
            (int(manifest["config"]["horizon"]), run_dir, manifest, catalog_sha)
        )
    entries.sort(key=lambda item: item[0])
    horizons = [item[0] for item in entries]
    if len(set(horizons)) != len(horizons):
        raise ValueError("reference run horizons must be unique")
    input_hashes = {item[2].get("input", {}).get("sha256") for item in entries}
    if len(input_hashes) != 1 or None in input_hashes:
        raise ValueError(
            "reference runs must use the same fingerprinted development input"
        )
    code_maps = [
        item[2].get("implementation", {}).get("sha256", {}) for item in entries
    ]
    if not code_maps[0] or any(mapping != code_maps[0] for mapping in code_maps[1:]):
        raise ValueError(
            "reference runs do not share one EDA implementation fingerprint"
        )
    reference_code_hashes = code_maps[0]
    for relative_path, expected_hash in reference_code_hashes.items():
        path = Path(relative_path)
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash
        ):
            raise ValueError(
                f"current EDA code differs from frozen reference run: {relative_path}"
            )
    configs = [item[2]["config"] for item in entries]
    return {
        "horizons": horizons,
        "development_input_sha256": next(iter(input_hashes)),
        "code_sha256": _canonical_hash(reference_code_hashes),
        "feature_catalog_sha256": _canonical_hash(
            [
                {"horizon": horizon, "sha256": catalog_sha}
                for horizon, _, _, catalog_sha in entries
            ]
        ),
        "scoring_config_sha256": _canonical_hash(configs),
        "code_fingerprints": reference_code_hashes,
        "configs": configs,
        "entries": entries,
    }


def _validate_cli_matches_bundle(
    args: argparse.Namespace, bundle: dict[str, object], requested_horizons: list[int]
) -> None:
    protocol_horizons = bundle["horizons"]
    if sorted(requested_horizons) != protocol_horizons:
        raise ValueError(
            "requested horizons must exactly match the frozen reference run horizons"
        )
    config_templates = bundle["configs"]
    config_by_horizon = {config["horizon"]: config for config in config_templates}
    for horizon in requested_horizons:
        expected = config_by_horizon[horizon]
        actual = {
            "input_path": _portable_path(args.input),
            "date_column": args.date_column,
            "value_column": args.value_column,
            "asset_column": args.asset_column or None,
            "asset": args.asset or None,
            "horizon": horizon,
            "rolling_window": args.rolling_window,
            "macro_input_path": _portable_path(args.macro_input),
            "cot_input_path": _portable_path(args.cot_input),
            "holdout_input_path": None,
            "fred_vintages_input_path": _portable_path(args.fred_vintages_input),
        }
        if expected != actual:
            raise ValueError(
                f"CLI scoring configuration differs from frozen reference for horizon {horizon}"
            )


class _JsonLogFormatter(logging.Formatter):
    """Emit stable JSON records suitable for command-line capture and automation."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {"level": record.levelname.lower(), "message": record.getMessage()}
        for name in (
            "event",
            "run_id",
            "run_dir",
            "suite_id",
            "horizons",
            "hypotheses",
            "error_type",
            "error_message",
        ):
            if hasattr(record, name):
                payload[name] = getattr(record, name)
        return json.dumps(payload, sort_keys=True, default=str)


def _logger() -> logging.Logger:
    logger = logging.getLogger("quant.eda.cli")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JsonLogFormatter())
        logger.addHandler(handler)
    return logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit, analyze, and screen candidate features for a financial time series."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("src/quant/data/cleaned/cleaned_market_prices.csv"),
    )
    parser.add_argument("--date-column", default="trade_date")
    parser.add_argument("--value-column", default="close")
    parser.add_argument("--asset-column", default="symbol")
    parser.add_argument(
        "--asset",
        default="XAUUSD",
        help="Asset identifier to select; defaults to XAUUSD",
    )
    parser.add_argument(
        "--macro-input",
        type=Path,
        help="Optional native cleaned macro CSV for descriptive audit",
    )
    parser.add_argument(
        "--cot-input",
        type=Path,
        help="Optional native cleaned COT CSV for descriptive audit",
    )
    parser.add_argument(
        "--fred-vintages-input",
        type=Path,
        help="Optional FRED date-level vintage snapshot CSV; audited separately and never treated as intraday available_at",
    )
    parser.add_argument(
        "--holdout-input",
        type=Path,
        help="Optional separate, later-dated market CSV for a final diagnostic; never use it to tune features",
    )
    horizon_group = parser.add_mutually_exclusive_group()
    horizon_group.add_argument(
        "--horizon",
        type=int,
        help="Forward native-observation label horizon (default: 1)",
    )
    horizon_group.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        help="Run an explicitly declared suite of distinct horizons with joint Holm correction",
    )
    parser.add_argument("--rolling-window", type=int, default=20)
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument(
        "--forward-status",
        action="store_true",
        help="Print safe sealed-collection coverage counts without reading price/target values",
    )
    parser.add_argument(
        "--forward-collection-root",
        type=Path,
        help="Collection directory containing precommit_protocol.json and sealed batches",
    )
    parser.add_argument(
        "--forward-protocol",
        type=Path,
        help="Precommit protocol JSON; required with --forward-status",
    )
    parser.add_argument(
        "--forward-precommit",
        action="store_true",
        help="Write a precommit protocol once from completed development reference runs",
    )
    parser.add_argument(
        "--forward-reference-runs",
        type=Path,
        nargs="+",
        help="Completed timestamped development run directories that freeze horizons/config/code/catalog",
    )
    parser.add_argument(
        "--forward-cutoff",
        help="Explicit timezone-aware exclusive forward bar_start boundary; never inferred",
    )
    parser.add_argument(
        "--forward-source-id", help="Provider/feed identifier to freeze in the protocol"
    )
    parser.add_argument(
        "--forward-instrument-id",
        help="Provider instrument identifier to freeze in the protocol",
    )
    parser.add_argument(
        "--forward-source-identity-status",
        choices=("UNVERIFIED", "VERIFIED"),
        default="UNVERIFIED",
    )
    parser.add_argument("--forward-source-evidence-ref")
    parser.add_argument("--forward-source-evidence-sha256")
    parser.add_argument(
        "--forward-source-evidence-json",
        type=Path,
        help="Signed source identity, instrument, clock, session, revision, and rights claims; trusted keys load from QUANT_TRUSTED_REVIEWERS_FILE",
    )
    parser.add_argument(
        "--forward-governance-status",
        choices=("UNVERIFIED", "PRECOMMITTED_AND_SEALED"),
        default="UNVERIFIED",
    )
    parser.add_argument(
        "--forward-embargo-native-observations",
        type=int,
        default=0,
        help="Freeze this many eligible development origins out of the one-time holdout fit",
    )
    parser.add_argument(
        "--forward-unseal-once",
        action="store_true",
        help="Claim and score a sealed forward collection once after validating its frozen reference runs",
    )
    parser.add_argument(
        "--unseal-token", help="Must exactly match the precommit protocol SHA-256"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.forward_precommit:
        required = {
            "--forward-collection-root": args.forward_collection_root,
            "--forward-reference-runs": args.forward_reference_runs,
            "--forward-cutoff": args.forward_cutoff,
            "--forward-source-id": args.forward_source_id,
            "--forward-instrument-id": args.forward_instrument_id,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise SystemExit("--forward-precommit requires " + ", ".join(missing))
        bundle = _reference_bundle(args.forward_reference_runs)
        frozen_horizons = bundle["horizons"]
        if args.horizons is not None and sorted(args.horizons) != frozen_horizons:
            raise ValueError("--horizons must match the completed reference runs")
        _validate_cli_matches_bundle(args, bundle, frozen_horizons)
        protocol = create_precommit_protocol(
            development_cutoff=args.forward_cutoff,
            source_id=args.forward_source_id,
            instrument_id=args.forward_instrument_id,
            horizons=frozen_horizons,
            development_input_sha256=bundle["development_input_sha256"],
            code_sha256=bundle["code_sha256"],
            feature_catalog_sha256=bundle["feature_catalog_sha256"],
            scoring_config_sha256=bundle["scoring_config_sha256"],
            source_identity_status=args.forward_source_identity_status,
            source_identity_evidence_ref=args.forward_source_evidence_ref,
            source_identity_evidence_sha256=args.forward_source_evidence_sha256,
            source_evidence_claims=(
                json.loads(
                    args.forward_source_evidence_json.read_text(encoding="utf-8")
                )
                if args.forward_source_evidence_json is not None
                else None
            ),
            untouched_governance_status=args.forward_governance_status,
            embargo_native_observations=args.forward_embargo_native_observations,
        )
        write_precommit_protocol_once(
            args.forward_collection_root / "precommit_protocol.json", protocol
        )
        status = (
            "BLOCKED"
            if protocol["source_identity_status"] != "VERIFIED"
            or protocol["untouched_governance_status"] != "PRECOMMITTED_AND_SEALED"
            else "PRECOMMITTED_AWAITING_FORWARD_COLLECTION"
        )
        print(
            json.dumps(
                {
                    "event": "forward_precommitted",
                    "status": status,
                    "protocol_sha256": protocol["protocol_sha256"],
                    "precommitted_at": protocol["precommitted_at"],
                    "development_cutoff_exclusive": protocol[
                        "development_cutoff_exclusive"
                    ],
                    "horizons": frozen_horizons,
                    "source_identity_status": protocol["source_identity_status"],
                    "untouched_governance_status": protocol[
                        "untouched_governance_status"
                    ],
                },
                sort_keys=True,
            )
        )
        return
    if args.forward_unseal_once:
        if (
            args.forward_collection_root is None
            or args.forward_reference_runs is None
            or args.unseal_token is None
        ):
            raise SystemExit(
                "--forward-unseal-once requires --forward-collection-root, --forward-reference-runs, and --unseal-token"
            )
        if args.holdout_input is not None:
            raise SystemExit(
                "--forward-unseal-once cannot be combined with status-only --holdout-input"
            )
        protocol_path = args.forward_protocol or (
            args.forward_collection_root / "precommit_protocol.json"
        )
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        verify_precommit_protocol(protocol)
        if args.unseal_token != protocol["protocol_sha256"]:
            raise ValueError(
                "--unseal-token must exactly match the precommit protocol SHA-256"
            )
        bundle = _reference_bundle(args.forward_reference_runs)
        requested_horizons = (
            args.horizons if args.horizons is not None else [args.horizon or 1]
        )
        _validate_cli_matches_bundle(args, bundle, requested_horizons)
        expected_hashes = {
            "development_input_sha256": bundle["development_input_sha256"],
            "code_sha256": bundle["code_sha256"],
            "feature_catalog_sha256": bundle["feature_catalog_sha256"],
            "scoring_config_sha256": bundle["scoring_config_sha256"],
        }
        if protocol.get("hashes") != expected_hashes:
            raise ValueError(
                "reference run input/code/catalog/scoring config does not match the precommit protocol"
            )
        if protocol.get("horizons_native_observations") != sorted(requested_horizons):
            raise ValueError("requested horizons do not match the precommit protocol")
        config = EDAConfig(
            input_path=args.input,
            date_column=args.date_column,
            value_column=args.value_column,
            asset_column=args.asset_column or None,
            asset=args.asset or None,
            horizon=requested_horizons[0],
            rolling_window=args.rolling_window,
            macro_input_path=args.macro_input,
            cot_input_path=args.cot_input,
            fred_vintages_input_path=args.fred_vintages_input,
        )
        results = run_precommitted_holdout_eda(
            config,
            args.output_root,
            requested_horizons,
            collection_root=args.forward_collection_root,
            protocol=protocol,
            confirmation_protocol_sha256=args.unseal_token,
            reference_run_dirs=args.forward_reference_runs,
        )
        for result in results:
            print(
                json.dumps(
                    {
                        "event": "forward_run_completed",
                        "run_id": result["run_id"],
                        "run_dir": str(result["run_dir"]),
                        "protocol_sha256": protocol["protocol_sha256"],
                    },
                    sort_keys=True,
                )
            )
        outcome = json.loads(
            (args.forward_collection_root / "unseal-outcome.json").read_text()
        )
        print(
            json.dumps(
                {
                    "event": "forward_evaluation_consumed",
                    "outcome": outcome["outcome"],
                    "outcome_sha256": outcome["outcome_sha256"],
                    "result_manifest_sha256": outcome["result_manifest_sha256"],
                },
                sort_keys=True,
            )
        )
        return
    if args.forward_status:
        if args.forward_protocol is None or args.forward_collection_root is None:
            raise SystemExit(
                "--forward-status requires --forward-protocol and --forward-collection-root"
            )
        protocol = json.loads(args.forward_protocol.read_text(encoding="utf-8"))
        status = forward_collection_status(args.forward_collection_root, protocol)
        print(
            json.dumps(
                {"event": "forward_status", **status}, sort_keys=True, default=str
            )
        )
        return
    logger = _logger()
    asset = args.asset or None
    asset_column = args.asset_column or None
    horizons = args.horizons
    config = EDAConfig(
        input_path=args.input,
        date_column=args.date_column,
        value_column=args.value_column,
        asset_column=asset_column,
        asset=asset,
        horizon=args.horizon or 1,
        rolling_window=args.rolling_window,
        macro_input_path=args.macro_input,
        cot_input_path=args.cot_input,
        holdout_input_path=args.holdout_input,
        fred_vintages_input_path=args.fred_vintages_input,
    )
    if horizons:
        try:
            results = run_eda_horizons(config, args.output_root, horizons)
        except Exception as exc:
            logger.error(
                "EDA run failed",
                extra={
                    "event": "run_failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:500],
                },
            )
            raise
        for result in results:
            logger.info(
                "EDA run complete",
                extra={
                    "event": "run_completed",
                    "run_id": result["run_id"],
                    "run_dir": result["run_dir"],
                },
            )
        suite = results[0]["evaluation"]["multi_horizon_search_adjustment"]
        logger.info(
            "Multi-horizon suite complete",
            extra={
                "event": "suite_completed",
                "suite_id": suite["suite_id"],
                "horizons": horizons,
                "hypotheses": suite["family_hypothesis_count"],
            },
        )
    else:
        try:
            result = run_eda(config, args.output_root)
        except Exception as exc:
            logger.error(
                "EDA run failed",
                extra={
                    "event": "run_failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:500],
                },
            )
            raise
        logger.info(
            "EDA run complete",
            extra={
                "event": "run_completed",
                "run_id": result["run_id"],
                "run_dir": result["run_dir"],
            },
        )


if __name__ == "__main__":
    main()
