"""Versioned evidence freshness for an opt-in, read-only decision experiment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any


class Freshness(str, Enum):
    MISSING = "missing"
    STALE = "stale"
    CONTRADICTORY = "contradictory"
    FRESH = "fresh"


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("evidence timestamps must include an offset")
    return value


@dataclass(frozen=True)
class Evidence:
    source: str
    version: int
    observed_at: datetime
    valid_until: datetime
    value: bool

    def __post_init__(self) -> None:
        if not self.source.strip() or type(self.version) is not int or self.version < 1:
            raise ValueError("evidence needs a trusted source name and positive version")
        if _aware(self.observed_at) >= _aware(self.valid_until):
            raise ValueError("valid_until must be later than observed_at")
        if type(self.value) is not bool:
            raise ValueError("evidence value must be boolean")

    @classmethod
    def from_v1(cls, payload: dict[str, Any]) -> Evidence:
        if payload.get("schema_version") != 1 or type(payload.get("schema_version")) is not int:
            raise ValueError("unsupported evidence schema version")
        return cls(payload["source"], payload["version"], _parse_timestamp(payload["observed_at"]),
                   _parse_timestamp(payload["valid_until"]), payload["value"])


def _parse_timestamp(value: str) -> datetime:
    return _aware(datetime.fromisoformat(value.removesuffix("Z") + (
        "+00:00" if value.endswith("Z") else ""
    )))


@dataclass(frozen=True)
class Invalidation:
    source: str
    through_version: int
    observed_at: datetime

    def __post_init__(self) -> None:
        _aware(self.observed_at)
        if not self.source.strip() or type(self.through_version) is not int or self.through_version < 1:
            raise ValueError("invalidation needs a source name and positive version")


def check_evidence(evidence: list[Evidence], invalidations: list[Invalidation],
                   at: datetime) -> tuple[Freshness, bool | None]:
    """Evaluate as of an explicit clock using only latest observed source versions."""
    _aware(at)
    seen = [entry for entry in evidence if entry.observed_at <= at]
    if not seen:
        return Freshness.MISSING, None
    floors: dict[str, int] = {}
    latest: dict[str, int] = {}
    for entry in invalidations:
        if entry.observed_at <= at:
            floors[entry.source] = max(floors.get(entry.source, 0), entry.through_version)
    for entry in seen:
        latest[entry.source] = max(latest.get(entry.source, 0), entry.version)
    eligible = [entry for entry in seen
                if entry.version == latest[entry.source] and entry.version > floors.get(entry.source, 0)
                and at < entry.valid_until]
    values = {entry.value for entry in eligible}
    if not values:
        return Freshness.STALE, None
    if len(values) > 1:
        return Freshness.CONTRADICTORY, None
    return Freshness.FRESH, values.pop()


def next_action(path_a_status: str, freshness: Freshness, value: bool | None,
                proposes_acting: bool) -> str:
    """Apply the recorded Path A veto before the optional Path B recommendation."""
    if path_a_status not in ("ready", "blocked", "abstain"):
        raise ValueError("a recorded Path A status is required")
    if path_a_status == "blocked" or value is False:
        return "abstain"
    if freshness == Freshness.CONTRADICTORY:
        return "clarify"
    if freshness in (Freshness.MISSING, Freshness.STALE):
        return "verify"
    if path_a_status == "ready" and value is True and proposes_acting:
        return "act"
    return "abstain"
