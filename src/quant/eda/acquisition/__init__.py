"""Acquisition contracts and append-only collection evidence."""

from quant.eda.acquisition.contracts import (
    BarBatch,
    BarRequest,
    EvidenceClaim,
    EvidenceStatus,
    MarketBarAdapter,
    SessionSchedule,
    audit_bar_batch,
    audit_session_gaps,
    evidence_artifact_status,
    load_trusted_reviewer_keys,
    sign_evidence_claim,
)
from quant.eda.acquisition.ledger import AppendOnlyBarLedger, LedgerConflict


def collect_sealed_batch(*args, **kwargs):
    """Lazy public wrapper to keep acquisition contracts importable from forward.py."""
    from quant.eda.acquisition.sealed_collector import collect_sealed_batch as collect

    return collect(*args, **kwargs)


__all__ = [
    "AppendOnlyBarLedger",
    "LedgerConflict",
    "BarBatch",
    "BarRequest",
    "EvidenceClaim",
    "EvidenceStatus",
    "MarketBarAdapter",
    "SessionSchedule",
    "audit_bar_batch",
    "audit_session_gaps",
    "evidence_artifact_status",
    "load_trusted_reviewer_keys",
    "sign_evidence_claim",
    "collect_sealed_batch",
]
