"""Versioned identity and observation contracts for date-labeled market bars.

Provider labels and session semantics are recorded as observed or assumed;
this module does not authenticate them or claim point-in-time availability.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd


IDENTITY_SCHEMA_VERSION = "quant.daily-bar-identity.v1"
FORECAST_IDENTITY_SCHEMA_VERSION = "quant.forecast-identity.v1"
UNVERIFIED = "UNVERIFIED"
UNVERIFIED_PROVIDER_SYMBOL = "UNVERIFIED_PROVIDER_SYMBOL"
REQUEST_ECHO_PREFIX = "REQUEST_ECHO:"
_MISSING_LABELS = {"", "not_supplied", "not supplied", "unknown", "none", "null"}


def _observed_label(value: Any) -> str:
    if value is None or pd.isna(value):
        return "UNVERIFIED_NULL"
    return str(value)


def _is_missing_label(value: Any) -> bool:
    return (
        value is None
        or pd.isna(value)
        or str(value).strip().casefold() in _MISSING_LABELS
    )


class IdentityContractError(ValueError):
    """Raised when identity or observed bars are ambiguous or inconsistent."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise IdentityContractError(f"{name} must be a non-empty explicit string")


@dataclass(frozen=True)
class DailyBarIdentity:
    """Immutable identity for one canonical daily-labeled OHLC feed.

    Values containing ``ASSUMED`` or ``UNVERIFIED`` deliberately preserve
    metadata gaps. A date label or provider field never implies PIT validity.
    """

    source_namespace: str
    provider_label: str
    provider_symbol: str
    canonical_symbol: str
    instrument_type: str
    venue_or_session_assumption: str
    bar_interval: str
    price_basis: str
    calendar_id_or_assumption: str
    timestamp_semantics: str
    timezone: str
    contract_version: str = IDENTITY_SCHEMA_VERSION
    source_identity_status: str = "OBSERVED_UNVERIFIED"
    timing_status: str = "UNVERIFIED"
    schema_version: str = IDENTITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            _require_text(name, value)
        if self.canonical_symbol != self.canonical_symbol.strip():
            raise IdentityContractError(
                "canonical_symbol must not contain surrounding whitespace"
            )
        if self.source_identity_status not in {"OBSERVED_UNVERIFIED", "VERIFIED"}:
            raise IdentityContractError(
                "source_identity_status must state observed or verified provenance"
            )
        if self.source_identity_status == "VERIFIED":
            raise IdentityContractError(
                "provider verification cannot be asserted by an identity declaration"
            )
        if self.timing_status not in {"UNVERIFIED", "ASSUMED_AFTER_COMPLETE_BAR"}:
            raise IdentityContractError(
                "timing_status must remain UNVERIFIED or explicitly ASSUMED"
            )
        if (
            self.schema_version != IDENTITY_SCHEMA_VERSION
            or self.contract_version != IDENTITY_SCHEMA_VERSION
        ):
            raise IdentityContractError("unsupported daily-bar identity schema version")
        if self.timezone != UNVERIFIED:
            try:
                ZoneInfo(self.timezone)
            except (ZoneInfoNotFoundError, TypeError) as exc:
                raise IdentityContractError(
                    "timezone must be a valid IANA timezone or explicit UNVERIFIED"
                ) from exc

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @property
    def identity_hash(self) -> str:
        return hashlib.sha256(_canonical_bytes(self.to_dict())).hexdigest()


@dataclass(frozen=True)
class FeedObservationContract:
    """Observed warehouse field values bound to a daily-bar identity."""

    identity: DailyBarIdentity
    observed_symbol: str
    observed_source: str
    observed_provider_symbol: str
    observed_source_interval: str
    requested_symbol: str | None = None
    requested_interval: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "observed_symbol",
            "observed_source",
            "observed_provider_symbol",
            "observed_source_interval",
        ):
            _require_text(name, getattr(self, name))
        if self.observed_symbol != self.identity.canonical_symbol:
            raise IdentityContractError(
                "observed symbol does not match canonical identity"
            )
        if self.observed_source.casefold() != self.identity.provider_label.casefold():
            raise IdentityContractError("observed source label does not match identity")
        for name in ("requested_symbol", "requested_interval"):
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)
        if (self.requested_symbol is None) != (self.requested_interval is None):
            raise IdentityContractError(
                "requested symbol and interval echoes must be recorded together"
            )
        if (
            self.identity.provider_symbol != UNVERIFIED_PROVIDER_SYMBOL
            and self.observed_provider_symbol != self.identity.provider_symbol
        ):
            raise IdentityContractError(
                "observed provider symbol does not match identity"
            )
        if (
            self.identity.bar_interval != "UNVERIFIED_INTERVAL"
            and self.observed_source_interval != self.identity.bar_interval
        ):
            raise IdentityContractError(
                "observed source interval does not match identity"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity.to_dict(),
            "identity_hash": self.identity.identity_hash,
            "observed_symbol": self.observed_symbol,
            "observed_source": self.observed_source,
            "observed_provider_symbol": self.observed_provider_symbol,
            "observed_source_interval": self.observed_source_interval,
            "requested_symbol": self.requested_symbol,
            "requested_interval": self.requested_interval,
            "status": "OBSERVED_UNVERIFIED",
            "timing_status": self.identity.timing_status,
        }


def identity_hash(identity: DailyBarIdentity | Mapping[str, Any]) -> str:
    """Hash a validated identity using stable canonical JSON."""
    if isinstance(identity, DailyBarIdentity):
        item = identity
    elif isinstance(identity, Mapping):
        try:
            item = DailyBarIdentity(**dict(identity))
        except TypeError as exc:
            raise IdentityContractError(
                f"identity fields do not match the versioned contract: {exc}"
            ) from exc
    else:
        raise IdentityContractError(
            "identity must be DailyBarIdentity or a normalized mapping"
        )
    return item.identity_hash


def forecast_identity_key(
    identity: DailyBarIdentity | Mapping[str, Any],
    *,
    origin_key: str,
    horizon: int,
    protocol_sha256: str,
    model_code_sha256: str,
    model_config_sha256: str,
    input_snapshot_sha256: str,
) -> str:
    """Build an idempotency key whose series identity cannot alias another feed."""
    for name, value in (
        ("origin_key", origin_key),
        ("protocol_sha256", protocol_sha256),
        ("model_code_sha256", model_code_sha256),
        ("model_config_sha256", model_config_sha256),
        ("input_snapshot_sha256", input_snapshot_sha256),
    ):
        _require_text(name, value)
    if horizon not in (1, 5, 20) or isinstance(horizon, bool):
        raise IdentityContractError(
            "horizon must be a frozen native-observation horizon: 1, 5, or 20"
        )
    for name, digest in (
        ("protocol_sha256", protocol_sha256),
        ("model_code_sha256", model_code_sha256),
        ("model_config_sha256", model_config_sha256),
        ("input_snapshot_sha256", input_snapshot_sha256),
    ):
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise IdentityContractError(f"{name} must be a lowercase SHA-256 digest")
    payload = {
        "schema_version": FORECAST_IDENTITY_SCHEMA_VERSION,
        "series_identity": (
            identity.to_dict()
            if isinstance(identity, DailyBarIdentity)
            else dict(identity)
        ),
        "series_identity_sha256": identity_hash(identity),
        "origin_key": origin_key,
        "horizon": horizon,
        "protocol_sha256": protocol_sha256,
        "model_code_sha256": model_code_sha256,
        "model_config_sha256": model_config_sha256,
        "input_snapshot_sha256": input_snapshot_sha256,
    }
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def identity_from_observed_labels(
    *,
    canonical_symbol: str,
    source: str,
    provider_symbol: str | None,
    source_interval: str | None,
) -> FeedObservationContract:
    """Construct a declared identity from warehouse labels without authenticating them."""
    if canonical_symbol not in KNOWN_MARKET_SYMBOLS:
        raise IdentityContractError(
            f"unsupported PostgreSQL market symbol: {canonical_symbol}"
        )
    if not source:
        raise IdentityContractError("observed source label is required")
    expected = KNOWN_MARKET_SYMBOLS[canonical_symbol]
    if source.casefold() != expected["source"].casefold():
        raise IdentityContractError(
            "observed source label differs from the Phase 23 inventory"
        )
    observed_provider = _observed_label(provider_symbol)
    requested_symbol = None
    if expected["provider_symbol"] == UNVERIFIED_PROVIDER_SYMBOL:
        if isinstance(provider_symbol, str) and provider_symbol.startswith(
            REQUEST_ECHO_PREFIX
        ):
            requested_symbol = provider_symbol[len(REQUEST_ECHO_PREFIX) :].strip()
            if not requested_symbol:
                raise IdentityContractError("requested_symbol echo is empty")
            if requested_symbol != canonical_symbol:
                raise IdentityContractError(
                    "requested_symbol echo conflicts with canonical symbol"
                )
            observed_provider = "not_supplied"
        elif not _is_missing_label(provider_symbol):
            raise IdentityContractError(
                "provider symbol is present where Phase 23 observed it as not supplied"
            )
        identity_provider = UNVERIFIED_PROVIDER_SYMBOL
    else:
        if provider_symbol != expected["provider_symbol"]:
            raise IdentityContractError(
                "observed provider symbol differs from the Phase 23 inventory"
            )
        identity_provider = str(provider_symbol)
    observed_interval = _observed_label(source_interval)
    requested_interval = None
    if (
        expected["interval"] == "UNVERIFIED_INTERVAL"
        and isinstance(source_interval, str)
        and source_interval.startswith(REQUEST_ECHO_PREFIX)
    ):
        requested_interval = source_interval[len(REQUEST_ECHO_PREFIX) :].strip()
        if not requested_interval:
            raise IdentityContractError("requested_interval echo is empty")
        observed_interval = "not_supplied"
    interval = (
        source_interval
        if not _is_missing_label(source_interval)
        else "UNVERIFIED_INTERVAL"
    )
    if requested_interval is not None:
        interval = "UNVERIFIED_INTERVAL"
    if (
        expected["interval"] != "UNVERIFIED_INTERVAL"
        and interval != expected["interval"]
    ):
        raise IdentityContractError(
            "observed interval differs from the Phase 23 inventory"
        )
    if (
        expected["interval"] == "UNVERIFIED_INTERVAL"
        and requested_interval is None
        and interval != "UNVERIFIED_INTERVAL"
    ):
        raise IdentityContractError(
            "unexpected interval supplied for a feed with no audited interval"
        )
    identity = DailyBarIdentity(
        source_namespace="postgresql.market_prices",
        provider_label=source,
        provider_symbol=identity_provider,
        canonical_symbol=canonical_symbol,
        instrument_type=expected["instrument_type"],
        venue_or_session_assumption="ASSUMED_NATIVE_OBSERVATION_ORDER; SESSION_UNVERIFIED",
        bar_interval=interval,
        price_basis="CLOSE_TO_CLOSE_OHLC_CLOSE",
        calendar_id_or_assumption="ASSUMED_NATIVE_SOURCE_CALENDAR; CALENDAR_UNVERIFIED",
        timestamp_semantics="TRADE_DATE_LABEL_ONLY; BAR_COMPLETION_UNVERIFIED",
        timezone=UNVERIFIED,
        timing_status="UNVERIFIED",
    )
    contract = FeedObservationContract(
        identity,
        canonical_symbol,
        source,
        observed_provider,
        observed_interval,
        requested_symbol,
        requested_interval,
    )
    return contract


KNOWN_MARKET_SYMBOLS: dict[str, dict[str, str]] = {
    "XAUUSD": {
        "source": "tradingview",
        "provider_symbol": "OANDA:XAUUSD",
        "interval": "1d",
        "instrument_type": "spot_metal_label_unverified",
    },
    "XAGUSD": {
        "source": "tradingview",
        "provider_symbol": "OANDA:XAGUSD",
        "interval": "1d",
        "instrument_type": "spot_metal_label_unverified",
    },
    "^GSPC": {
        "source": "yfinance",
        "provider_symbol": UNVERIFIED_PROVIDER_SYMBOL,
        "interval": "UNVERIFIED_INTERVAL",
        "instrument_type": "equity_index_label_unverified",
    },
    "^VIX": {
        "source": "yfinance",
        "provider_symbol": UNVERIFIED_PROVIDER_SYMBOL,
        "interval": "UNVERIFIED_INTERVAL",
        "instrument_type": "volatility_index_level_label_unverified",
    },
    "DX-Y.NYB": {
        "source": "yfinance",
        "provider_symbol": UNVERIFIED_PROVIDER_SYMBOL,
        "interval": "UNVERIFIED_INTERVAL",
        "instrument_type": "dollar_index_label_unverified",
    },
}


def resolve_alias(
    alias: str, contracts: Sequence[FeedObservationContract]
) -> FeedObservationContract:
    """Resolve exact canonical/provider labels; reject ambiguous provider aliases."""
    _require_text("alias", alias)
    matches = [
        item
        for item in contracts
        if alias in {item.identity.canonical_symbol, item.identity.provider_symbol}
    ]
    unique = {item.identity.identity_hash: item for item in matches}
    if not unique:
        raise IdentityContractError(f"unregistered symbol alias: {alias}")
    if len(unique) != 1:
        raise IdentityContractError(f"ambiguous symbol alias: {alias}")
    return next(iter(unique.values()))


def validate_observations(
    frame: pd.DataFrame, contract: FeedObservationContract
) -> dict[str, Any]:
    """Check ordered OHLC observations while treating gaps as calendar facts only."""
    required = {
        "trade_date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "ohlc_valid",
        "source",
        "provider_symbol",
        "source_interval",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise IdentityContractError(
            f"observation rows are missing required fields: {missing}"
        )
    if frame.empty:
        return {
            "status": "PENDING_DATA",
            "row_count": 0,
            "identity_hash": contract.identity.identity_hash,
            "reasons": ["no observations"],
        }
    checks = (
        ("symbol", contract.observed_symbol),
        ("source", contract.observed_source),
    )
    for column, expected in checks:
        values = frame[column].fillna("UNVERIFIED").astype(str)
        if not values.eq(expected).all():
            raise IdentityContractError(
                f"mixed or conflicting {column} values in one feed"
            )
    for column, observed, request_echo in (
        (
            "provider_symbol",
            contract.observed_provider_symbol,
            contract.requested_symbol,
        ),
        (
            "source_interval",
            contract.observed_source_interval,
            contract.requested_interval,
        ),
    ):
        values = frame[column].map(
            lambda value: None
            if value is None or pd.isna(value) or not str(value).strip()
            else str(value).strip()
        )
        if request_echo is None:
            allowed = {observed}
        elif column == "provider_symbol":
            allowed = {observed, f"{REQUEST_ECHO_PREFIX}{request_echo}"}
        else:
            allowed = {observed, f"{REQUEST_ECHO_PREFIX}{request_echo}"}
        if not values.isin(allowed).all():
            raise IdentityContractError(
                f"mixed or conflicting {column} request echo in one feed"
            )
    dates = pd.to_datetime(frame.trade_date, errors="coerce", utc=True)
    if dates.isna().any():
        raise IdentityContractError("trade_date contains invalid or missing labels")
    if dates.duplicated().any():
        raise IdentityContractError("duplicate bar date in one series identity")
    if not dates.is_monotonic_increasing:
        raise IdentityContractError(
            "bar dates must be chronological; sort before validation"
        )
    values = (
        frame[["open", "high", "low", "close"]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )
    if not np.isfinite(values).all() or (values <= 0).any():
        raise IdentityContractError("OHLC values must be finite and positive")
    o, h, low, c = values.T
    if not ((h >= np.maximum(o, c)) & (low <= np.minimum(o, c)) & (h >= low)).all():
        raise IdentityContractError("OHLC inequalities fail")
    if frame.ohlc_valid.isna().any() or not frame.ohlc_valid.astype(bool).all():
        raise IdentityContractError(
            "stored OHLC validity flag is not true for all observations"
        )
    gaps = dates.diff().dt.days.dropna().astype(int)
    return {
        "status": "ELIGIBLE_EXPLORATORY",
        "row_count": int(len(frame)),
        "first_trade_date": dates.iloc[0].date().isoformat(),
        "last_trade_date": dates.iloc[-1].date().isoformat(),
        "identity_hash": contract.identity.identity_hash,
        "source_identity_status": "OBSERVED_UNVERIFIED",
        "timing_status": "UNVERIFIED",
        "duplicate_count": 0,
        "invalid_ohlc_count": 0,
        "calendar_day_step_counts": {
            str(int(k)): int(v) for k, v in gaps.value_counts().sort_index().items()
        },
        "gap_interpretation": "date-label spacing only; not authenticated missing sessions",
        "raw_observations_persisted": False,
    }
