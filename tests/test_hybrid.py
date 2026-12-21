# ruff: noqa: E402 -- skip torch imports on Path A
import pytest

torch = pytest.importorskip("torch")
from akasha_model.decision import decision_logits
from akasha_model.hybrid import Hybrid, links
from akasha_model.hybrid_bench import batch, dossier, tiny


def test_links():
    assert links([(["a", "b", "c"], [["a", "b"]]), (["a"], [])], 2).tolist() == [
        [0, 2],
        [1, 3],
        [0, 2],
        [1, 3],
        [4, -1],
        [5, -1],
        [6, -1],
        [7, -1],
    ]
    for ids, g in [(["a", "a"], []), (["a"], [["b"]]), (["a"], [["a", "a"]]), ([""], [])]:
        with pytest.raises(ValueError):
            links([(ids, g)])


def test_link_scope_and_order():
    torch.manual_seed(7)
    model = Hybrid(tiny()).eval()
    b = batch([dossier(3), dossier(7)], "cpu", 1)
    original = model(b)
    isolated = decision_logits(model.base, b)
    torch.testing.assert_close(original[[4, 9]], isolated[[4, 9]])
    b["input_ids"][0, 2:9] = 80
    b["target"].fill_(float("nan"))
    updated = model(b)
    assert not torch.allclose(updated[1], original[1])
    torch.testing.assert_close(updated[4:], original[4:])
    idx = torch.tensor([1, 0, 3, 2, 4, 5, 6, 7, 8, 9])
    shuffled = {k: v[idx] if len(v) == len(idx) else v for k, v in b.items()}
    shuffled["links"] = b["links"]
    torch.testing.assert_close(model(shuffled), updated[idx])
    b["links"] = torch.arange(10)[:, None]
    torch.testing.assert_close(model(b), decision_logits(model.base, b))


def test_tied_refinement():
    model = Hybrid(tiny(), "v2", 4).eval()
    b = batch([dossier(7)], "cpu", 1)
    calls = []
    hook = model.mix.register_forward_hook(lambda *args: calls.append(1))
    outputs = model.trace(b)
    hook.remove()
    assert len(calls) == len(outputs) == 4
    first = Hybrid(tiny()).eval()
    first.load_state_dict(model.state_dict())
    torch.testing.assert_close(first(b), outputs[0])
    torch.testing.assert_close(model(b), outputs[-1])
    assert (outputs[-1][~b["marker_mask"]] == -1e4).all()
    outputs[-1].sum().backward()
    assert model.mix.in_proj_weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        Hybrid(tiny(), "v2", 5)
    with torch.no_grad():
        model.base.scorer[-1].bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        model(b)


def test_oscillation():
    from akasha_model.hybrid import unstable

    a = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    assert unstable([a, a.flip(1), a]).all()
    assert not unstable([a, a, a]).any()


def test_paths():
    from akasha_model.hybrid_routes import Routes

    routes = Routes(32, {"read": [("get", "file"), ("get", "mail")], "send": [("put", "mail")]})
    assert routes.membership(["new", "read"], 3).sum((1, 2)).tolist() == [0, 2, 0]
    assert routes.membership([], 2).sum() == 0
    with pytest.raises(ValueError):
        routes.membership(["read", "read"], 2)
    b = batch([dossier(3)], "cpu", 1)
    model = Hybrid(tiny(), "v3", paths=routes.paths)
    b["paths"] = torch.stack(
        [routes.membership(["send", "new", "read"], 5)] + [routes.membership([], 5)] * 4
    )
    bias, _ = routes(model.encode(b), b)
    assert bias[0, 1] == 0 and bias[0, 2] > 0 and not bias[1:].any()
    assert model(b).softmax(-1)[0, 1] > 0


def test_codes_no_teacher_leakage(tmp_path):
    from akasha_model.hybrid import load_hybrid, save_hybrid
    from akasha_model.hybrid_codes import pretrain, reconstruction, semantic_key

    b = batch([dossier(3)], "cpu")
    model = Hybrid(tiny(), "v4").eval()
    tok = model.generator.tokenizer
    pretrain(tok, [b], 2)
    assert not any(p.requires_grad for p in tok.parameters())
    assert len(reconstruction(tok, b)["used"]) == 2
    expected = model(b)
    assert torch.equal(b["keys"][0], b["keys"][1][b["option_order"][1].argsort()])
    del b["target"], b["label"], b["valid"], b["valid_mask"]
    torch.testing.assert_close(expected, model(b))
    path = tmp_path / "v4.pt"
    save_hybrid(model, path)
    copy = load_hybrid(path, tiny())
    torch.testing.assert_close(expected, copy(b))
    b["keys"][0, 0] = semantic_key("choice", "unseen")
    assert torch.isfinite(copy(b)).all()
    data = torch.load(path, weights_only=True)
    data["version"] = 99
    torch.save(data, path)
    with pytest.raises(ValueError):
        load_hybrid(path, tiny())


def test_rlcd_gradient_and_union():
    from akasha_model.hybrid_bench import PATHS
    from akasha_model.hybrid_loss import Weights, objective, tuple_loss

    c = next(dossier(i) for i in range(128) if len(dossier(i).valid) == 2)
    b = batch([c], "cpu")
    model = Hybrid(tiny(), "v3", paths=PATHS)
    aux = {}
    logits = model.trace(b, aux)[0]
    objective(model, b, logits, aux, Weights()).backward()
    assert model.base.encoder.token.weight.grad.abs().sum() > 0
    assert model.routes.intent.weight.grad.abs().sum() > 0
    perfect = (b["target"] + 1e-10).log()
    assert tuple_loss(perfect, b) < 1e-5
    wrong = perfect.clone()
    wrong[2:4] = wrong[2:4].roll(1, 1)
    assert tuple_loss(wrong, b) > 10
    b["valid_mask"].zero_()
    assert tuple_loss(logits, b) == 0


def test_compact_adaptive():
    from akasha_model.hybrid_adaptive import Policy, adaptive

    b = batch([dossier(3), dossier(7)], "cpu", 1)
    model = Hybrid(tiny(), "v2", 4).eval()
    sizes = []
    hook = model.mix.register_forward_hook(lambda m, i, o: sizes.append(len(i[0])))
    t = torch.ones(4, 3)

    def conflict(p):
        return torch.arange(len(p)) > 0

    out, counts, stop = adaptive(model, b, 5, Policy("conflict", 0), t, conflict)
    hook.remove()
    assert sizes == [10, 5] and counts.tolist() == [1, 2] and not stop.any()
    fixed = model.trace(b)
    torch.testing.assert_close(out[5:], fixed[1][5:])
    torch.testing.assert_close(out[:5], fixed[0][:5])
    # Even a confidently wrong prediction may exit early. No oracle access.
    b["target"].fill_(0)
    assert adaptive(model, b, 5, Policy("margin", 1), t, conflict)[1].tolist() == [1, 1]
    assert adaptive(model, b, 5, Policy("margin", 0, milliseconds=0), t, conflict)[2].all()
    assert adaptive(model, b, 5, Policy("entropy", 0), t, conflict)[2].all()
    b["links"][0, 0] = 5
    with pytest.raises(ValueError):
        adaptive(model, b, 5, Policy("margin", 0), t, conflict)


def test_entropy_uses_most_uncertain_field():
    from akasha_model.hybrid_adaptive import uncertainty

    p = torch.tensor([[[1.0, 0.0], [0.5, 0.5]]])
    assert uncertainty(p, torch.zeros(1), "entropy").item() == pytest.approx(1.0)


def test_forced_complete_rvq_matches_fixed():
    from akasha_model.hybrid_adaptive import Policy, adaptive
    from akasha_model.hybrid_policy_bench import requests

    m = Hybrid(tiny(), "v4").eval()
    b = requests([dossier(3), dossier(4)], "cpu")
    logits, passes, stop = adaptive(
        m, b, 5, Policy("conflict", 0), torch.ones(2, 3), lambda p: torch.ones(len(p))
    )
    assert stop.all() and (passes == 2).all()
    torch.testing.assert_close(logits, m(b))


def test_budget_cycle_nan_and_confident_error():
    from akasha_model.hybrid_adaptive import Policy, adaptive

    m = Hybrid(tiny(), "v2", 4).eval()
    b = batch([dossier(3)], "cpu", 1)
    t = torch.ones(4, 3)

    def run(winners, policy):
        def replace_logits(module, inputs, out):
            scores = torch.zeros_like(out)
            scores[:, next(winners), 0] = 100.0
            return scores

        hook = m.base.scorer.register_forward_hook(replace_logits)
        try:
            return adaptive(m, b, 5, policy, t, lambda p: torch.ones(len(p)))
        finally:
            hook.remove()

    _, passes, stop = run(iter([0, 1, 0, 1]), Policy("conflict", 0, 4))
    assert stop.all() and passes.item() == 3
    label = int(b["label"][0])
    wrong = int(label == 0)
    logits, passes, stop = run(iter([wrong]), Policy("margin", 0.1))
    assert not stop.any() and passes.item() == 1 and int(logits[0].argmax()) != label
    with torch.no_grad():
        m.base.scorer[-1].bias.fill_(float("nan"))
    assert adaptive(m, b, 5, Policy("margin", 1), t, lambda p: torch.zeros(len(p)))[2].all()


def test_linked_prepared_state_with_mixed_types():
    from akasha_model.hybrid_bench import questions
    from akasha_model.hybrid_shared import LinkedState
    from akasha_model.multitask import (
        MultiQuestionCollator,
        MultiQuestionTinyScorer,
        validate_multi,
    )

    examples = [
        validate_multi(
            dict(
                context=c.state,
                questions=[
                    dict(q, id=str(j), options=list(q.get("options", [])))
                    for j, q in enumerate(questions(c))
                ],
            )
        )
        for c in [dossier(3), dossier(7)]
    ]
    batch_data = MultiQuestionCollator()(examples)
    base = MultiQuestionTinyScorer().eval()
    model = LinkedState(base)
    encoded = base.encode_states(batch_data["states"], choice=True)
    ref = base(batch_data)
    direct = model(batch_data, examples, [[], []], encoded)
    torch.testing.assert_close(direct, ref)
    mixed = model(batch_data, examples, [[["0", "2", "3"]], []], encoded)
    for k in ref:
        assert not torch.allclose(mixed[k][0], ref[k][0])
        torch.testing.assert_close(mixed[k][1:], ref[k][1:])
