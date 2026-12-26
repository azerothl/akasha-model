# ruff: noqa: E402 -- skip torch imports on Path A
import pytest

torch = pytest.importorskip("torch")
from akasha_model.hybrid_bench import SPLITS, assess, batch, canonical, dossier, paired, summarize


def test_oracle_and_views():
    cases = [dossier(k) for ids in SPLITS.values() for k in ids]
    assert len({c.key for c in cases}) == 320
    assert any("missing" in c.state for c in cases)
    c = next(c for c in cases if len(c.valid) == 2)
    b = batch([c], "cpu")
    t = canonical(b["target"], b).reshape(5, 2, 5).transpose(0, 1)
    assert torch.equal(t[0], t[1])
    p = torch.nn.functional.one_hot(torch.tensor(c.valid), 5).float()
    report, hits = summarize([c, c], p, t)
    assert report["exact"] == 1 and report["brier"] == pytest.approx(0.1)
    assert paired(hits - hits) == [0, 0, 0]
    p[0, 0] = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])
    wrong = assess(c, p[0])
    assert wrong["conflict"] and wrong["false_ready"]
    assert not assess(next(x for x in cases if x.veto), p[0])["ready"]


def test_adaptive_bench_separates_batch_quality_from_request_deadline(monkeypatch):
    from akasha_model import hybrid_policy_bench as bench
    from akasha_model.hybrid_adaptive import Policy, adaptive
    from akasha_model.hybrid_bench import Hybrid, tiny

    model = Hybrid(tiny(), "v2", 2).eval()
    b = bench.requests([dossier(3)], "cpu")
    t = torch.ones(2, 3)

    def elapsed(*args, **kwargs):
        if "clock" not in kwargs:
            # Simulate the deadline expiring before evaluation begins.
            ticks = iter([0.0, 2.0])
            kwargs["clock"] = lambda: next(ticks)
        return adaptive(*args, **kwargs)

    monkeypatch.setattr(bench, "adaptive", elapsed)
    policy = Policy("margin", 1)
    _, passes, stop = bench.run(model, b, policy, t)
    assert (passes == 0).all() and stop.all()
    _, passes, stop = bench.run(model, b, policy, t, offline=True)
    assert (passes == 1).all() and not stop.any()
    _, passes, stop = bench.run(model, b, Policy("margin", 1, milliseconds=0), t, offline=True)
    assert (passes == 0).all() and stop.all()
