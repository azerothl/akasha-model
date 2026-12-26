import pytest

pytest.importorskip("torch")

from akasha_model.routing import ARMS, Router, describe, fit_tree


def test_single_dispatch_and_checkpoint(tmp_path):
    states = ["a", "a b", "a b c"]
    tree = fit_tree([describe(s) for s in states], [[0, 1, 1], [1, 0, 1], [1, 1, 0]], minimum=1)
    path = tmp_path / "router.json"
    Router(tree).save(path)
    router = Router.load(path)
    calls = []

    def expert(name, state):
        calls.append(name)
        return state

    for s, k in zip(states, ARMS, strict=True):
        assert router.dispatch(s, {a: lambda x, a=a: expert(a, x) for a in ARMS}) == (k, s)
    assert calls == list(ARMS)
    assert describe({"x": 1, "a": 2}) == describe({"a": 2, "x": 1})
    path.write_text('{"version":2}')
    with pytest.raises(ValueError):
        Router.load(path)


def test_router_rejects_bad_costs_and_tree():
    with pytest.raises(ValueError):
        fit_tree([[0]], [[float("nan")]])
    for tree in (-1, 3, [1000, 1, 1, 2], [0, float("inf"), 1, 2], [0, 2, 1, -1]):
        with pytest.raises(ValueError):
            Router(tree)


def test_routing_cost_changes_selected_branch():
    assert fit_tree([[0], [0]], [[1, 0], [1, 0]]) == 1
    assert fit_tree([[0], [0]], [[1, 5], [1, 0]]) == 0


def test_prepared_dispatch_matches_direct_scoring():
    import torch

    from akasha_model.continuous import PreparedSchema
    from akasha_model.hybrid import Hybrid, tiny
    from akasha_model.routing import PreparedRouter

    models = dict(
        v0=tiny().eval(),
        bound=Hybrid(tiny(), "bound").eval(),
        latent=Hybrid(tiny(), "latent", 4).eval(),
    )
    questions = [dict(id="move", type="choice", instructions="pick", options=["z", "a"])]
    for i, arm in enumerate(ARMS):
        runner = PreparedRouter(Router(i), models, questions)
        name, p = runner.predict("file A")
        assert name == arm
        torch.testing.assert_close(
            p, PreparedSchema(models[arm], questions).probabilities("file A")
        )
    with pytest.raises(ValueError):
        PreparedRouter(Router(0), dict(models, latent=models["bound"]), questions)
