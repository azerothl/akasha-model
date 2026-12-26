from pathlib import Path
from types import SimpleNamespace

import pytest


def test_structural_head_starts_from_compact_and_respects_permutations():
    torch = pytest.importorskip("torch")
    from akasha_model.relay import Transfer, distillation, pair_distributions, pair_indices

    torch.manual_seed(17)
    net = Transfer(1, True).eval()
    ids = torch.randint(0, 100, (6, 3, 64))
    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    bias = torch.randn(len(options))
    indices = pair_indices(options)
    with torch.no_grad():
        net.net.head.output[0].weight.normal_(std=0.1)
    original, _ = net.net(0, ids, options, bias, None, None)
    out = net(0, ids, options, bias, indices)
    torch.testing.assert_close(original, out[0])
    align = torch.nn.Linear(64, 64, bias=False)
    teacher = tuple(torch.randn_like(v) for v in out)
    labels = torch.arange(len(ids))
    loss = distillation(out, teacher, labels, indices, "structure", align)
    loss.backward()
    for layer in (net.pair[0], align, net.net.encoder.table):
        assert torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.abs().sum() > 0
    with torch.no_grad():
        net.pair[0].weight.normal_()
        order = torch.randperm(len(options))
        a = net(0, ids, options, bias, indices)[0]
        b = net(0, ids, options[order], bias[order], indices[:, order])[0]
        torch.testing.assert_close(a[:, order], b)
        p = pair_distributions(a, indices)
        torch.testing.assert_close(p.sum(2), torch.ones(6, 10))
        torch.testing.assert_close(p, pair_distributions(b, indices[:, order]))
        torch.testing.assert_close(
            p[:, 0, 5], a.softmax(1)[:, (options[:, 0] == 1) & (options[:, 1] == 0)].sum(1)
        )


def test_equal_step_control_ignores_teacher():
    torch = pytest.importorskip("torch")
    from akasha_model.relay import distillation

    scores = torch.randn(4, 8)
    y = torch.arange(4)
    loss = distillation((scores, None, None, None), None, y, None, "ce", None)
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(scores, y))


def test_temporal_metric_handles_singletons_and_abstention():
    torch = pytest.importorskip("torch")
    from akasha_model.relay import TemporalMetric

    net = TemporalMetric(8)
    x = torch.randn(6, 8)
    loss = net.loss(x, torch.tensor([0, 1, 1, 2, 3, 4]))
    loss.backward()
    assert torch.isfinite(loss) and net.centers.grad.abs().sum() > 0
    assert (net.eval().classify(x, 3) == -1).all()


def test_local_support_rejects_disagreement_and_unsafe_margin():
    torch = pytest.importorskip("torch")
    from akasha_model.relay import LocalSupport

    # Class 0 makes a held-out mistake at gap 0.3. Class 1 accepts a negative at 0.4.
    def match(x, leave_out=False):
        return x[:, 0].long(), None, x[:, 1]

    metric = SimpleNamespace(classify=lambda x: x[:, 2].long())
    index = SimpleNamespace(labels=torch.tensor([1, 1]), match=match)
    model = LocalSupport(
        metric, index, torch.tensor([[0, 0.3], [1, 0.9]]), torch.tensor([[1, 0.4]])
    )
    x = torch.tensor([[0, 0.3, 0], [1, 0.4, 1], [1, 0.6, 0], [0, 0.6, 0], [1, 0.8, 1]])
    assert model.classify(x).tolist() == [-1, -1, -1, 0, 1]


def test_partial_risk_counts_dossiers_and_abstains_when_underpowered():
    np = pytest.importorskip("numpy")
    from akasha_model.relay_policy import Partial, partial_certificate

    p = np.ones((100, 5))
    correct = np.ones_like(p, dtype=bool)
    correct[0, :3] = False
    cutoff, rows = partial_certificate(p, correct)
    assert rows[0][1:3] == (100, 1)
    assert cutoff > 1
    p[0, :3] = 0.1
    cutoff, rows = partial_certificate(p, correct)
    assert cutoff == 0.8 and rows[0][1:3] == (100, 0)
    assert partial_certificate(p[:40], correct[:40])[0] > 1
    model = Partial(np.zeros(1), cutoff)
    assert model.emit(np.arange(5), p[0]).tolist() == [-1, -1, -1, 3, 4]
    with pytest.raises(ValueError):
        partial_certificate(p[:, 1:], correct)
    with pytest.raises(ValueError):
        partial_certificate(p, correct.astype(int))
    with pytest.raises(ValueError):
        partial_certificate(p, correct, grid=())
    with pytest.raises(ValueError):
        partial_certificate(p * np.nan, correct)


def test_partial_fit_uses_only_probabilities_and_domains():
    np = pytest.importorskip("numpy")
    from akasha_model.relay_policy import Partial

    rng = np.random.default_rng(42)
    mass, marg, domain = rng.random(100), rng.random((100, 5)), np.eye(3)[np.arange(100) % 3]
    correct = rng.random(marg.shape) < marg
    model = Partial.fit(mass, marg, domain, correct)
    p = model.predict(mass, marg, domain)
    assert p.shape == correct.shape
    assert p[correct].mean() > p[~correct].mean()
    dual = np.column_stack((mass, rng.random(100)))
    np.testing.assert_allclose(p, model.predict(dual, marg, domain))


def test_gain_gate_protects_rolling_window_and_ignores_nonpositive_gain():
    np = pytest.importorskip("numpy")
    from akasha_model.relay_policy import Gain

    raw = np.ones((100, 11))
    domain = np.ones((100, 1))
    y = np.zeros((100, 5))
    slow = raw.copy()
    slow[:, :5] = 0
    for capped in (True, False):
        neutral = Gain.fit(raw, raw, domain, y, capped)
        assert not neutral.choose(raw[:1], domain[:1], neutral.start())
        gate = Gain.fit(raw, slow, domain, y, capped)
        tracker = gate.start()
        decisions = [gate.choose(raw[:1], domain[:1], tracker) for _ in range(250)]
        assert sum(decisions) == (12 if capped else 250)
        if capped:
            assert max(sum(decisions[i : i + 100]) for i in range(151)) == 4


def test_dispatch_runs_second_model_only_when_requested(monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("transformers")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from stream_official import Serve

    from akasha_model.relay_policy import Gain

    counts = [0, 0]

    def graph(i):
        def forward(b):
            counts[i] += 1
            return torch.full((1, 12 - i), float(i))

        return None, forward

    gate = Gain(np.array([1.0] + [0.0] * 9), 0.02, True)
    svc = Serve.__new__(Serve)
    svc.ds = {"task": None}
    svc.calls = {("task", "fast"): graph(0), ("task", "slow"): graph(1)}
    svc.cuts, svc.policy, svc.gates = {}, {}, {}
    svc.experiment = SimpleNamespace(
        base=("dispatch",), limited={}, routed={}, refinement={"dispatch": ("fast", "slow", gate)}
    )
    items = [({"workflow": "task"}, None, {"native": {}})] * 100
    outputs, _, routes = svc.run(items, ("dispatch",))
    assert counts == [132, 8]  # 32 warmups, then reset the budget for real requests.
    assert routes["dispatch"] == ["slow"] * 4 + ["fast"] * 96
    assert outputs["dispatch"].shape == (100, 11)
    assert outputs["dispatch"][:, 0].sum() == 4
