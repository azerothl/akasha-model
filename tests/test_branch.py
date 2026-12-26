import pytest


@pytest.mark.parametrize("origin", ["scale", "compact"])
def test_full_native_model_has_trainable_encoder_and_fresh_predictor(origin):
    torch = pytest.importorskip("torch")
    from akasha_model.branch import NativeNCM

    torch.manual_seed(17)
    net = NativeNCM(origin, 1)
    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    ids = torch.randint(0, 100, (6, 3, 64))
    bank = torch.randn(4, 384)
    bias = torch.zeros(len(options))
    scores, _ = net(0, ids, options, bias, bank, bank)
    torch.testing.assert_close(scores, torch.zeros_like(scores))
    with torch.no_grad():
        net.head.output[0].weight.normal_()
    scores, _ = net(0, ids, options, bias, bank, bank)
    scores[:, 0].sum().backward()
    assert all(p.requires_grad for p in net.encoder.parameters())
    assert next(net.first.parameters()).grad.abs().sum() > 0
    table = net.encoder.base.table if origin == "scale" else net.encoder.table
    assert table.weight.grad.abs().sum() > 0


def test_distinct_trajectories_keep_first_and_fallback_matches_greedy():
    torch = pytest.importorskip("torch")
    from akasha_model.branch import Trajectories, greedy
    from akasha_model.stream_forecast import NextContext

    torch.manual_seed(17)
    net = Trajectories(NextContext()).eval()
    x = torch.randn(3, 3, 384)
    bank, codes = torch.randn(2, 7, 384)
    bank = torch.nn.functional.normalize(bank, dim=1)
    with torch.no_grad():
        net.gate[-1].weight.zero_()
        net.gate[-1].bias.fill_(-10)
        a = net.pooled(x, bank, codes, False)
        torch.testing.assert_close(a, greedy(net.first, x, bank, codes))
        torch.testing.assert_close(net.pooled(x, bank, codes, True), net.first(x))
        net.gate[-1].bias.fill_(10)
        pred, use = net(x, bank, codes)
        assert use.all()
        torch.testing.assert_close(pred[:, 0], net.first(x))
        assert not torch.allclose(net.pooled(x, bank, codes, False), a)
        idx = torch.randperm(len(bank))
        shuffled, _ = net(x, bank[idx], codes[idx])
        torch.testing.assert_close(pred, shuffled)


def test_gain_is_zero_for_missing_targets_and_prefers_observed_wins():
    torch = pytest.importorskip("torch")
    from akasha_model.branch import gain_target

    bank = torch.eye(2)
    a = bank[0].expand(3, 2, 2)
    b = bank[1].expand_as(a)
    label, w = gain_target(a, b, torch.tensor([[-1, -1], [0, -1], [1, 1]]), bank)
    assert label.tolist() == [0, 0, 1]
    assert w[0] == 0 and w[2] > w[1] > 0


def test_teacher_only_supervises_repaired_fields_and_zero_init_is_identity():
    torch = pytest.importorskip("torch")
    from akasha_model.branch import Specialist, correction_targets, specialist_loss

    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    baseline = torch.zeros(2, 32)
    baseline[:, 0] = 4
    teacher = baseline.flip(1)
    y = options[[0, 1]]
    repair, delta = correction_targets(baseline, teacher, y, options)
    assert repair.nonzero().tolist() == [[1, 4]]
    assert delta[~repair].abs().sum() == 0
    assert delta[1, 4, 1] > 0
    head = Specialist(1)
    out = head(0, torch.randn(2, 3, 384), torch.randn(2, 384), baseline, options)
    torch.testing.assert_close(out[0], baseline)
    loss = specialist_loss(*out, baseline, torch.tensor([0, 1]), repair, delta)
    loss.backward()
    assert head.output[0].weight.grad.abs().sum() > 0


def test_open_operator_abstains_on_low_margin_and_keeps_temporal_states_distinct():
    torch = pytest.importorskip("torch")
    from akasha_model.branch import RelationIndex, resolve_open

    keys = torch.eye(4).repeat_interleave(3, 0)
    labels = torch.arange(4).repeat_interleave(3)
    index = RelationIndex(keys, labels, torch.ones(1, 4))
    assert index.classify(torch.eye(4)).tolist() == [0, 1, 2, 3]
    assert index.classify(torch.ones(1, 4)).item() == -1
    old = torch.tensor([[100.0, 0.0]]).expand(7, -1)
    tag = torch.tensor([0, 1, 2, 3, -1, -1, -1])
    changed = torch.tensor([True] * 5 + [False, True])
    present = torch.tensor([True] * 6 + [False])
    p, state = resolve_open(old, old.flip(1), tag, changed, present)
    assert state.argmax(1).tolist() == [0, 3, 2, 0, 4, 0, 1]
    assert p[0].argmax() == 1 and p[3].argmax() == 0
    assert p[[1, 2, 4, 6]].sum() < 1e-6
    torch.testing.assert_close(state.sum(-1), torch.ones(7))


def test_semantic_ridge_learns_an_explicit_abstention_class():
    torch = pytest.importorskip("torch")
    from akasha_model.branch import RelationRidge

    keys = torch.eye(5).repeat_interleave(4, 0)
    labels = torch.arange(4).repeat_interleave(4)
    index = RelationRidge(keys[:16], labels, keys[16:])
    assert index.classify(torch.eye(5)).tolist() == [0, 1, 2, 3, -1]


def test_batch_replay_keeps_online_precision_at_saturated_probabilities(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from stream_official import Hierarchy, calibration_inputs, replay

    raw = np.ones((1, 11), dtype=np.float32)
    domain = np.ones((1, 1))
    params = dict(field=[8.0] + [0.0] * 12, joint=[-11.5, 1.0, 0.0, 0.0, 0.0], threshold=0.5)
    h = Hierarchy(np.array(params["field"]), np.array(params["joint"]))
    p = h.predict(*calibration_inputs(raw), domain)[1]
    promoted = h.predict(*calibration_inputs(raw.astype(float)), domain)[1]
    assert abs(p[0] - promoted[0]) > 1e-6

    def serve(items, arms, live=False, fitted=None):
        output = np.column_stack((raw, p, p >= 0.5)) if live else raw
        return {"test": output}, {"test": [0.5]}, {"test": ["test"]}

    service = SimpleNamespace(experiment=SimpleNamespace(arms=("test",)), ds=["t"], run=serve)
    replay(service, [({"workflow": "t"}, None, None)], {"calibration": {"test": params}}, 17)


def test_removing_each_operator_matches_refitting_on_the_same_features():
    torch = pytest.importorskip("torch")
    from akasha_model.branch import StableRelation

    torch.manual_seed(29)
    keys = torch.randn(15, 8)
    labels = torch.arange(5).repeat_interleave(3)
    model = StableRelation(keys[:12], labels[:12], keys[12:])
    query = torch.randn(4, 8)
    actual = model.leave_one_out(query)
    q = torch.nn.functional.normalize(query - model.center, dim=1)
    for i in range(len(keys)):
        keep = torch.arange(len(keys)) != i
        x = model.x[keep]
        target = torch.nn.functional.one_hot(labels[keep], 5).float()
        w = torch.linalg.solve(x @ x.T + 0.25 * torch.eye(len(x)), target)
        torch.testing.assert_close(actual[:, i], q @ x.T @ w, atol=2e-6, rtol=1e-5)
    predictions = model.classify(query)
    assert ((predictions == -1) | (actual.argmax(-1) == predictions[:, None]).all(1)).all()
