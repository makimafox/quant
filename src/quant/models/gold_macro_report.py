"""Compatibility imports for the organized Gold macro report module."""

from __future__ import annotations

from quant.models.gold_macro import report as _implementation


def __getattr__(name: str):
    return getattr(_implementation, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_implementation)))


if __name__ == "__main__":
    raise SystemExit(_implementation.main())
