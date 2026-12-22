import pytest


def test_transfer_only_changes_trusted_field_terms():
    torch = pytest.importorskip("torch")
    from akasha_model.repair import selected_target

    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    anchor = torch.zeros(1, len(options))
    teacher = (options.float() @ torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))[None]
    held = (options.float() @ torch.tensor([-1.0, 2.0, 3.0, 4.0, 5.0]))[None]
    labels = torch.tensor([30])  # true tuple 11110
    scores, trust = selected_target(anchor, teacher, options, labels, held)
    assert trust.tolist() == [[False, True, True, True, False]]
    expected = (options.float() @ torch.tensor([0.0, 2.0, 3.0, 4.0, 0.0]))[None]
    torch.testing.assert_close(scores.softmax(1), expected.softmax(1))
    rejected, trust = selected_target(anchor, teacher, options, torch.zeros(1, dtype=torch.long))
    assert not trust.any()
    torch.testing.assert_close(rejected, anchor)


def test_selective_distillation_permutation_of_valid_tuples():
    torch = pytest.importorskip("torch")
    from akasha_model.repair import selected_target

    torch.manual_seed(29)
    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    a, b, c = torch.randn(3, 5, len(options))
    order = torch.randperm(len(options))
    y = torch.arange(5)
    base, trust = selected_target(a, b, options, y, c)
    swapped, mask = selected_target(
        a[:, order], b[:, order], options[order], order.argsort()[y], c[:, order]
    )
    torch.testing.assert_close(mask, trust)
    torch.testing.assert_close(swapped, base[:, order])


@pytest.mark.parametrize("latent", [False, True])
def test_residual_identity_bounds_and_gradients(latent):
    torch = pytest.importorskip("torch")
    from akasha_model.repair import Repair, indicator, repair_loss

    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    net = Repair(2, latent).eval()
    scores = torch.randn(8, len(options))
    table = indicator(options)
    h = torch.randn(8, 64) if latent else None
    out = net(1, scores, table, h)
    torch.testing.assert_close(out[0], scores)
    loss = repair_loss(out, scores, torch.arange(8), options)
    loss.backward()
    assert net.layers[1][-1].weight.grad.abs().sum() > 0
    assert net.layers[0][-1].weight.grad is None
    with torch.no_grad():
        net.layers[1][-1].weight.normal_()
        corrected, gates = net(1, scores, table, h)
        assert ((corrected - scores).abs() <= gates.sum(1, keepdim=True) + 1e-5).all()
        order = torch.randperm(len(options))
        permuted, _ = net(1, scores[:, order], table[order], h)
        torch.testing.assert_close(permuted, corrected[:, order])


def test_projected_head_reuses_features_and_has_zero_target_fixed_point():
    torch = pytest.importorskip("torch")
    from akasha_model.repair import indicator, project_residual, projected

    torch.manual_seed(17)
    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    scores = torch.randn(8, len(options))
    out = (scores, torch.randn(8, 3, 384), torch.randn(8, 384), torch.randn(8, 64))
    y = torch.arange(8)
    w, b = project_residual(out, scores, options, y)
    torch.testing.assert_close(projected(out, w, b, indicator(options)), scores)
    teacher = 4 * torch.nn.functional.one_hot(y, len(options)).float()
    w, b = project_residual(out, teacher, options, y)
    fixed = projected(out, w, b, indicator(options))
    assert torch.isfinite(fixed).all()
    assert torch.nn.functional.cross_entropy(fixed, y) < torch.nn.functional.cross_entropy(
        scores, y
    )


def test_directional_probabilities_and_swapped_roles():
    torch = pytest.importorskip("torch")
    from akasha_model.branch import resolve_open
    from akasha_model.repair import Directional

    net = Directional(8).eval()
    x = torch.randn(5, 7, 8)
    torch.testing.assert_close(net(x).sum(-1), torch.ones(5, 7))
    loss = net.loss(x, torch.arange(5))
    loss.backward()
    assert net.read[-1].weight.grad.abs().sum() > 0
    assert (net.classify(x, 8) == -1).all()
    op = torch.tensor([0, 1, 2, 3, -1])
    mask = torch.ones(5, dtype=torch.bool)
    a = torch.tensor([[30.0, 0.0]]).expand(5, -1)
    b = a.flip(1)
    for first, last in ((a, b), (b, a)):
        status, state = resolve_open(first, last, op, mask, mask)
        torch.testing.assert_close(status[0], last[0].softmax(0))
        torch.testing.assert_close(status[3], first[3].softmax(0))
        assert state[1, 3] > 0.999 and state[2, 2] > 0.999 and state[4, 4] == 1
        assert status[4].sum() == 0


def test_calibration_selects_coefficients_on_validation_only():
    np = pytest.importorskip("numpy")
    from akasha_model.repair_risk import GRID, adapt, blend, fit

    rng = np.random.default_rng(411)

    def cases(n):
        p = rng.random((n, 5))
        return p.prod(1), p, np.eye(2)[np.arange(n) % 2], rng.random((n, 5)) < p

    source, cal = cases(150), cases(60)
    h, p, (a, b) = adapt(source, cal)
    assert a in GRID and b in GRID
    prior = fit(source)
    local = fit(cal)
    np.testing.assert_allclose(h.joint, blend(prior, local, a)[0].joint)
    np.testing.assert_allclose(p.weights, blend(prior, local, b)[1].weights)
    assert np.isfinite(p.predict(*cal[:3])).all()
    assert np.isfinite(h.predict(*cal[:3])[1]).all()
    with pytest.raises(ValueError):
        adapt(source, cases(9))
