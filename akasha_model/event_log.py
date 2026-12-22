"""Replayable local observation history. Source identity is supplied by the host."""

import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Observation:
    field: str
    source: str
    at: int
    value: str | None
    expires: int | None = None

    def __post_init__(self):
        if (
            not all(isinstance(s, str) and s.strip() for s in (self.field, self.source))
            or type(self.at) is not int
        ):
            raise ValueError("invalid event metadata")
        if self.expires is not None and (type(self.expires) is not int or self.expires <= self.at):
            raise ValueError("invalid validity interval")
        if self.value is not None and (not isinstance(self.value, str) or not self.value.strip()):
            raise ValueError("use None for a withdrawal")


class EventLog:
    def __init__(self, authorities):
        self.authorities = {k: frozenset(v) for k, v in authorities.items()}
        self.events = []

    def append(self, event):
        if not isinstance(event, Observation) or event.field not in self.authorities:
            raise ValueError("unknown field or observation")
        self.events.append(event)

    def resolve(self, now):
        if type(now) is not int:
            raise ValueError("invalid snapshot time")
        latest = {}
        for e in self.events:
            if e.at > now or e.source not in self.authorities[e.field]:
                continue
            current = latest.get(e.field)
            if current is None or e.at > current[0].at:
                latest[e.field] = [e]
            elif e.at == current[0].at:
                current.append(e)
        result = {}
        for field in self.authorities:
            items = latest.get(field, [])
            # Expiry or withdrawal never reactivates an older permission.
            values = {e.value if e.expires is None or now < e.expires else None for e in items}
            result[field] = values.pop() if len(values) == 1 else None
        return result

    def snapshot(self):
        return json.dumps(
            {"version": 1, "events": [asdict(e) for e in self.events]}, ensure_ascii=False
        )

    @classmethod
    def restore(cls, raw, authorities):
        payload = json.loads(raw)
        if (
            not isinstance(payload, dict)
            or payload.get("version") != 1
            or not isinstance(payload.get("events"), list)
        ):
            raise ValueError("unsupported event history version")
        result = cls(authorities)
        for event in payload["events"]:
            result.append(Observation(**event))
        return result
