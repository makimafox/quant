"""Compatibility entry point for the organized Gold macro pipeline."""

from __future__ import annotations

from quant.models.gold_macro.pipeline import main, run_pipeline

__all__ = ["main", "run_pipeline"]


if __name__ == "__main__":
    raise SystemExit(main())
