import itertools

import pytest

from akasha_model.event_log import EventLog, Observation

AUTH = {"permission": ["owner", "review"]}


def test_replay_never_restores_revoked_permission():
    rows = [
        Observation("permission", "owner", 2, "granted"),
        Observation("permission", "review", 4, None),
        Observation("permission", "external", 5, "granted"),
        Observation("permission", "owner", 8, "new", expires=10),
    ]
    for ordering in itertools.permutations(rows):
        log = EventLog(AUTH)
        for event in ordering:
            log.append(event)
        saved = EventLog.restore(log.snapshot(), AUTH)
        assert [saved.resolve(t)["permission"] for t in (1, 2, 4, 7, 8, 10)] == [
            None,
            "granted",
            None,
            None,
            "new",
            None,
        ]
        assert EventLog.restore(log.snapshot(), {"permission": []}).resolve(8)["permission"] is None


def test_tied_conflict_requires_fresh_observation():
    log = EventLog(AUTH)
    log.append(Observation("permission", "owner", 1, "granted"))
    log.append(Observation("permission", "review", 1, "denied"))
    assert log.resolve(1)["permission"] is None
    log.append(Observation("permission", "owner", 2, "denied"))
    assert log.resolve(2)["permission"] == "denied"
    with pytest.raises(ValueError):
        log.append(Observation("other", "owner", 3, None))
    with pytest.raises(ValueError):
        Observation("permission", "owner", 3, "granted", 3)
    with pytest.raises(ValueError):
        EventLog.restore('{"version":2}', AUTH)


def test_native_pack_and_gradients():
    torch = pytest.importorskip("torch")
    from akasha_model.history_fusion import NativeStudent, trigrams

    keys = torch.tensor([trigrams(t, 64) for t in ("accord reçu", "ordre annulé", "a" * 500)])
    assert keys.shape == (3, 64) and keys.max() < 8192
    net = NativeStudent()
    h = net(keys)
    torch.testing.assert_close(h.norm(dim=1), torch.ones(3))
    h[:, 0].sum().backward()
    assert net.table.weight.grad.abs().sum() > 0


def test_fusion_can_recover_frozen_prior():
    torch = pytest.importorskip("torch")
    from akasha_model.history_fusion import Fusion

    opts = torch.cartesian_prod(*[torch.arange(2)] * 5)
    net = Fusion(opts, 8).eval()
    prior = torch.rand(3, len(opts))
    net.scale.zero_()
    torch.testing.assert_close(net(torch.randn(3, 8), prior), prior)


def test_invalid_provenance_and_time_fail_closed():
    with pytest.raises(ValueError):
        Observation("permission", ["owner"], 1, "granted")
    with pytest.raises(ValueError):
        EventLog(AUTH).resolve(float("nan"))
    with pytest.raises(ValueError):
        EventLog.restore('{"version":1}', AUTH)
