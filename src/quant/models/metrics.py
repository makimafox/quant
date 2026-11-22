"""Compatibility imports for forecast and trading evaluation metrics."""

from quant.evaluation import metrics as _implementation

__all__ = [name for name in dir(_implementation) if not name.startswith("_")]


def __getattr__(name: str):
    return getattr(_implementation, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_implementation)))
