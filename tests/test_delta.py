import pytest

from akasha_model.delta_memory import SnapshotEncoder, temporal
from akasha_model.event_log import EventLog, Observation


def test_temporal_requires_distinct_evidence():
    assert not temporal({"trace_summary": {"steps": 9}})
    assert not temporal({"thread": [{"text": "a"}, {"text": "a"}]})
    assert temporal({"thread": [{"text": "a"}, {"text": "b"}]})
    assert not temporal({"delivery": {"date": "today"}})
    assert temporal({"delivery": {"date": "today"}, "payment": {"status": "late"}})
    assert not temporal({"alert": {"id": 1}, "history": {"prior_alerts_90d": 0}})
    assert temporal({"alert": {"id": 1}, "history": {"prior_alerts_90d": 1}})


def test_update_reuses_unchanged_fields_and_forgets_invalid_values():
    calls = []

    def encode(values):
        calls.append(values)
        return [s.upper() for s in values]

    state = SnapshotEncoder(encode)
    auth = {"a": ["owner", "other"], "b": ["owner"]}
    log = EventLog(auth)
    log.append(Observation("a", "owner", 2, "first", expires=5))
    log.append(Observation("b", "owner", 2, "second"))
    log.append(Observation("a", "other", 1, "stale"))
    log.append(Observation("b", "other", 4, "invalid"))
    assert state.update(log.resolve(2)) == {"a": "FIRST", "b": "SECOND"}
    assert state.update(log.resolve(4)) == {"a": "FIRST", "b": "SECOND"}
    assert state.update(log.resolve(5)) == {"a": None, "b": "SECOND"}
    log.append(Observation("a", "owner", 6, "first"))
    log.append(Observation("b", "owner", 6, None))
    assert state.update(log.resolve(6)) == {"a": "FIRST", "b": None}
    log.append(Observation("a", "other", 6, "dispute"))
    assert state.update(log.resolve(6)) == {"a": None, "b": None}
    assert calls == [["first", "second"], ["first"]]


def test_encoder_failure_cannot_restore_previous_state():
    calls = []

    def encode(values):
        calls.append(values)
        return [] if "fail" in values else values

    state = SnapshotEncoder(encode)
    state.update({"key": "old"})
    with pytest.raises(ValueError):
        state.update({"key": "fail"})
    assert state.update({"key": "old"}) == {"key": "old"}
    assert len(calls) == 3


def test_vectorized_trigrams_equal_reference():
    pytest.importorskip("torch")
    import numpy as np

    from akasha_model.history_fusion import pack_trigrams, trigrams

    strings = ["", "État accepté", "☀" * 300, "a" * 384, "Aß." * 400, "\0é𐐷"]
    for width in (1, 63, 64, 384):
        out = np.full((len(strings), width), -1, dtype=np.int64)
        pack_trigrams(strings, out)
        assert out.tolist() == [trigrams(t, width) for t in strings]
    with pytest.raises(ValueError):
        pack_trigrams(["wrong"], out)
    with pytest.raises(ValueError):
        pack_trigrams(strings, out.astype(np.uint8))
