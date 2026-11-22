"""Read-only monitoring and explicit commit/maturity CLI for Phase 24."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from quant.eda.multi_asset_forward_workflow import (
    DEFAULT_LEDGER,
    DEFAULT_PROTOCOL,
    MultiAssetForwardError as MultiAssetForwardError,
    check,
    forecast_once,
    load_protocol,
    mature_once,
    preflight,
    status,
)


TZ = ZoneInfo("Asia/Bangkok")


def _create_run(
    root: Path,
    now: datetime | None = None,
    *,
    phase: str = "phase24_multiasset_forward",
) -> Path:
    stamp = (now or datetime.now(TZ)).astimezone(TZ)
    stem = stamp.strftime(f"%Y-%m-%d_%H-%M-%S_{phase}")
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / stem
    index = 1
    while candidate.exists():
        candidate = root / f"{stem}_{index:02d}"
        index += 1
    candidate.mkdir()
    return candidate


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def _manifest(run: Path) -> dict:
    artifacts = []
    for path in sorted(
        p for p in run.rglob("*") if p.is_file() and p.name != "manifest.json"
    ):
        data = path.read_bytes()
        artifacts.append(
            {
                "path": path.relative_to(run).as_posix(),
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    manifest = {
        "schema_version": "1.0.0",
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    _write_json(run / "manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=("preflight", "status", "check", "freshness", "forecast", "mature"),
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument(
        "--commit",
        action="store_true",
        help="required to persist forecast or maturity events; default is dry-run",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.commit and args.operation not in {"forecast", "mature"}:
        build_parser().error("--commit is valid only for forecast and mature")
    run = _create_run(
        args.output_root,
        phase=(
            "phase25_ingestion_freshness"
            if args.operation == "freshness"
            else "phase24_multiasset_forward"
        ),
    )
    try:
        if args.operation == "preflight":
            result = preflight(protocol_path=args.protocol)
        elif args.operation == "status":
            result = status(protocol_path=args.protocol, ledger_path=args.ledger)
        elif args.operation in {"check", "freshness"}:
            result = check(protocol_path=args.protocol, ledger_path=args.ledger)
            if args.operation == "freshness":
                result = {**result, "operation": "freshness"}
        elif args.operation == "forecast":
            result = forecast_once(
                commit=args.commit, protocol_path=args.protocol, ledger_path=args.ledger
            )
        else:
            result = mature_once(
                commit=args.commit, protocol_path=args.protocol, ledger_path=args.ledger
            )
        protocol = load_protocol(args.protocol)
        _write_json(run / "protocol.json", protocol)
        _write_json(run / "result.json", result)
        if isinstance(result.get("assets"), dict):
            _write_json(run / "asset_identity_and_eligibility.json", result["assets"])
        if isinstance(result.get("ledger"), dict):
            _write_json(run / "ledger_status.json", result["ledger"])
        if args.operation == "freshness" and isinstance(
            result.get("freshness_status"), dict
        ):
            _write_json(run / "freshness_status.json", result["freshness_status"])
            _write_json(
                run / "warehouse_inventory.json",
                {
                    "database_snapshot_id": result.get("database_snapshot_id"),
                    "read_only": result.get("read_only"),
                    "symbols": result.get("source_quality_by_asset", {}),
                    "raw_rows_persisted": False,
                },
            )
            _write_json(
                run / "ledger_anchor_audit.json",
                {
                    "phase21": result.get("phase21"),
                    "phase24": result.get("phase24_ledger"),
                    "ledger_mutated": False,
                },
            )
        summary = {
            "operation": args.operation,
            "result_status": result.get("status"),
            "protocol_sha256": protocol["protocol_sha256"],
            "ledger_path": str(args.ledger),
            "commit_requested": bool(args.commit),
            "forecast_committed": bool(result.get("forecast_committed", False)),
            "target_labels_read": bool(
                result.get(
                    "target_query_performed",
                    result.get("future_target_rows_read", False),
                )
            ),
            "raw_rows_persisted": False,
            "research_classification": "UNVERIFIED_EXPLORATORY_REAL",
            "pit": "UNVERIFIED",
            "run_directory": str(run),
        }
        _write_json(run / "run_summary.json", summary)
        manifest = _manifest(run)
        result["run_directory"] = str(run)
        result["artifact_count"] = manifest["artifact_count"]
        print(
            json.dumps(
                result,
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
                default=str,
            )
        )
        return 0
    except Exception as exc:
        failure = {
            "status": "FAILED_CLOSED",
            "operation": args.operation,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "raw_rows_persisted": False,
        }
        _write_json(run / "failure.json", failure)
        _manifest(run)
        print(json.dumps(failure, sort_keys=True, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
