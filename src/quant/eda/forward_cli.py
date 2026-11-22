"""CLI for the frozen EWMA prospective forecast ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from quant.eda.forward_workflow import (
    DEFAULT_LEDGER,
    DEFAULT_PROTOCOL,
    ForwardWorkflowError as ForwardWorkflowError,
    audit,
    create_run_directory,
    forecast_once,
    mature_once,
    preflight,
    status,
    synthetic_lifecycle_demo,
    verify_run_manifest,
    write_run_artifacts,
)


def _print(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, sort_keys=True, indent=2, default=str, allow_nan=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=("preflight", "forecast", "status", "mature", "audit", "demo"),
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument(
        "--verify-run",
        type=Path,
        help="Existing Phase 21 run directory to verify during audit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute current-origin EWMA without persisting a forecast; never reads targets",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_dir = None
    ledger_path = args.ledger
    try:
        run_dir = create_run_directory(args.output_root)
        if args.operation == "preflight":
            result = preflight(args.protocol)
        elif args.operation == "forecast":
            result = forecast_once(
                protocol_path=args.protocol,
                ledger_path=ledger_path,
                dry_run=args.dry_run,
            )
        elif args.operation == "status":
            result = status(ledger_path)
        elif args.operation == "mature":
            result = mature_once(protocol_path=args.protocol, ledger_path=ledger_path)
        elif args.operation == "demo":
            ledger_path = run_dir / "synthetic_ledger.sqlite"
            result = synthetic_lifecycle_demo(
                protocol_path=args.protocol, ledger_path=ledger_path
            )
        else:
            result = audit(protocol_path=args.protocol, ledger_path=ledger_path)
            if args.verify_run:
                result["verified_run"] = verify_run_manifest(args.verify_run)
        artifacts = write_run_artifacts(
            args.operation,
            result,
            output_root=args.output_root,
            protocol_path=args.protocol,
            ledger_path=ledger_path,
            run_dir=run_dir,
        )
        result["run_artifacts"] = artifacts
        _print(result)
        return 0
    except Exception as exc:
        failure = {
            "status": "BLOCKED_OPERATIONAL_PRECONDITION",
            "operation": args.operation,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "classification": None,
        }
        if run_dir is not None:
            try:
                failure["run_artifacts"] = write_run_artifacts(
                    f"{args.operation}_failed",
                    failure,
                    output_root=args.output_root,
                    protocol_path=args.protocol,
                    ledger_path=ledger_path,
                    run_dir=run_dir,
                )
            except Exception as artifact_exc:
                # A malformed/missing protocol still receives a checksummed failure record.
                failure["artifact_writer_error"] = (
                    f"{type(artifact_exc).__name__}: {artifact_exc}"
                )
                try:
                    run_dir.mkdir(parents=True, exist_ok=True)
                    error_path = run_dir / "failure.json"
                    error_path.write_text(
                        json.dumps(failure, sort_keys=True, indent=2) + "\n"
                    )
                    digest = hashlib.sha256(error_path.read_bytes()).hexdigest()
                    protocol_digest = (
                        hashlib.sha256(args.protocol.read_bytes()).hexdigest()
                        if args.protocol.is_file()
                        else None
                    )
                    manifest = {
                        "operation": args.operation,
                        "status": failure["status"],
                        "protocol_file_sha256": protocol_digest,
                        "artifact": {
                            "name": error_path.name,
                            "sha256": digest,
                            "bytes": error_path.stat().st_size,
                        },
                    }
                    manifest["manifest_sha256"] = hashlib.sha256(
                        json.dumps(
                            manifest, sort_keys=True, separators=(",", ":")
                        ).encode()
                    ).hexdigest()
                    (run_dir / "failure_manifest.json").write_text(
                        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
                    )
                except Exception as fallback_exc:
                    failure["failure_artifact_error"] = (
                        f"{type(fallback_exc).__name__}: {fallback_exc}"
                    )
        _print(failure)
        return 2


if __name__ == "__main__":
    sys.exit(main())
