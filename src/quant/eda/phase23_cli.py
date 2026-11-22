"""Command line for the bounded, read-only Phase 23 multi-asset EDA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from quant.eda.phase23_comprehensive import PROTOCOL, Phase23Error, run_phase23


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--inventory-only",
        action="store_true",
        help="inventory current PostgreSQL sources and quality",
    )
    modes.add_argument(
        "--outlier-audit",
        action="store_true",
        help="audit the single preidentified XAGUSD extreme",
    )
    modes.add_argument(
        "--eda-all",
        action="store_true",
        help="run bounded descriptive EDA and ledger integrity audit (default)",
    )
    modes.add_argument(
        "--ledger-contract-dry-run",
        action="store_true",
        help="read-only Phase21 chain check and draft identity contract",
    )
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument(
        "--ledger",
        type=Path,
        help="Phase21 ledger path; opened in SQLite read-only mode",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mode = (
        "inventory-only"
        if args.inventory_only
        else "outlier-audit"
        if args.outlier_audit
        else "ledger-contract-dry-run"
        if args.ledger_contract_dry_run
        else "eda-all"
    )
    kwargs = {
        "mode": mode,
        "output_root": args.output_root,
        "protocol_path": args.protocol,
    }
    if args.ledger is not None:
        kwargs["ledger_path"] = args.ledger
    try:
        result = run_phase23(**kwargs)
    except (Phase23Error, OSError, ValueError) as exc:
        print(
            json.dumps({"status": "FAILED_CLOSED", "error": str(exc)}, sort_keys=True),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
