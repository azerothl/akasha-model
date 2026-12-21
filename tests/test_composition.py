import pytest

torch = pytest.importorskip("torch")
from akasha_model.composition import cutoff, field_votes, fit_router, independent, route  # noqa: E402


def test_cutoff_keeps_ties_and_fails_closed():
    r = torch.tensor([0.1, 0.2, 0.2, 0.3])
    errors = torch.tensor([False, False, True, True])
    assert cutoff(r, errors, minimum=2) == -1
    assert cutoff(r, errors, minimum=1).item() == pytest.approx(0.1)
    assert cutoff(r, errors, limit=0.5, minimum=2).item() == pytest.approx(0.3)


def test_composition_can_recover_an_unseen_pair():
    sim = torch.eye(2)[None]
    labels = torch.nn.functional.one_hot(torch.tensor([[0, 0], [1, 1]]), 2).float()
    weights = torch.eye(2)
    result = field_votes(sim, labels, weights, 1)
    opts = torch.cartesian_prod(torch.arange(2), torch.arange(2))
    assert opts[independent(result, opts).argmax(1)].tolist() == [[0, 1]]
    torch.testing.assert_close(result, field_votes(sim.flip(1), labels.flip(0), weights, 1))


def test_select_learned_fallback():
    p = torch.tensor([[[0.8, 0.2], [0.2, 0.8]]]).repeat(32, 1, 1)
    params = fit_router(p, torch.zeros(32, dtype=torch.long))
    chosen, risk, idx = route(p, params)
    assert (idx == 0).all() and (risk < 0.1).all()
    torch.testing.assert_close(chosen, p[:, 0])
