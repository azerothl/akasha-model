from copy import deepcopy

import numpy as np
import pytest

from akasha_model.blend import SECURITY, TRACE
from akasha_model.ledger import INVOICE, SUPPORT
from akasha_model.pattern_risk import PatternFields, PatternRisk, design
from akasha_model.stride import WIDTH, MassRisk, choose, inputs, joint_fit, scale
from akasha_model.turn_edge import EdgeDialogue, fit_edges
from akasha_model.turns import BINS, Speaker


@pytest.mark.parametrize(
    "task,c",
    [
        (
            INVOICE,
            dict(
                invoice=dict(total_usd=23),
                purchase_order=dict(total_usd=22),
                payment=dict(days_until_due=4),
            ),
        ),
        (
            SUPPORT,
            dict(
                thread=[
                    dict(role="customer", text="my refund"),
                    dict(role="agent", text="confirmed"),
                ]
            ),
        ),
        (
            SECURITY,
            dict(alert=dict(rule="new_country_login"), context=dict(asset_criticality="high")),
        ),
        (TRACE, dict(task="check", trace_summary=dict(duration_s=12, steps=6, tool_errors=2))),
    ],
)
def test_width_identity_and_blind_features(task, c):
    original = deepcopy(c)
    x = inputs(task, c)
    assert len(x) == WIDTH and x[0] == 1 and np.isfinite(x).all()
    assert c == original
    assert inputs(task, dict(c, questions=[{"label": 1}], id="other", metadata="noisy")) == x
    if task == SUPPORT:
        c["thread"][1]["text"] = "refund immediately"
        assert inputs(task, c) == x


def test_decision_fit_is_equivariant_to_tuple_order():
    torch = pytest.importorskip("torch")
    options = torch.cartesian_prod(*(torch.arange(2) for _ in range(5)))
    x = torch.tensor([[1.0, -1.0], [1.0, 1.0]] * 9)
    y = torch.tensor([[0] * 5, [1] * 5] * 9)
    soft = torch.nn.functional.one_hot(y, 5)
    order = torch.arange(31, -1, -1)
    with torch.no_grad():
        w = joint_fit(x, options, y, soft)
        reordered = joint_fit(x, options[order], y, soft)
    assert torch.equal(options[(x @ w).argmax(1)], y)
    torch.testing.assert_close(w[:, order], reordered, atol=2e-5, rtol=1e-4)
    assert scale(x @ w, -(x @ w), options, y) == 0
    with pytest.raises(ValueError, match="tuple"):
        joint_fit(x, options[1:], y, soft)


def test_router_returns_only_one_eligible_path():
    for k, name in enumerate(("linked", "targeted", "mixture")):
        assert choose(np.eye(3)[k], np.eye(3)) == name


def test_pattern_mixture_remains_a_distribution_and_respects_abstention():
    rng = np.random.default_rng(42)
    args = (np.array([0.0, 0.4, 1.0]), rng.uniform(size=(3, 5)), np.eye(3))
    x, z = design(*args)
    weights = (rng.normal(size=(x.shape[1], 15)), rng.normal(size=(z.shape[1], 15)))
    model = MassRisk(*weights)
    p = model.distribution(*args)
    base = PatternRisk(*weights).distribution(*args)
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_allclose(p[:, 0], (base[:, 0] + args[0]) / 2)
    np.testing.assert_allclose(p[:, 1] / p[:, 2], base[:, 1] / base[:, 2])
    gate = PatternFields(model)
    score = gate.predict(*args)
    np.testing.assert_allclose(score.min(1), p[:, 0])
    assert (gate.emit(np.ones_like(score), score) == -1).all()


def test_explicit_speakers_and_tied_times_are_protected():
    examples = [("Can you", "help me", True), ("Hello?", "Welcome.", False)] * 10
    model = EdgeDialogue(
        Speaker(np.zeros(BINS + 1)), np.zeros(2), np.zeros((2, 2)), edge=fit_edges(examples)
    )
    assert model.continuation("Can you", "help me") > 0.5
    assert model.continuation("Hello?", "Welcome.") < 0.5
    thread = [
        dict(role="customer", text="Can you", timestamp=1),
        dict(role="unknown", text="help me", timestamp=2),
    ]
    assert [m["role"] for m in model.resolve(thread[::-1])] == ["customer", "customer"]
    thread[1]["role"] = "agent"
    assert model.resolve(thread[::-1]) == thread
    thread[0]["timestamp"] = 2
    assert model.resolve(thread) is None
    with pytest.raises(ValueError):
        fit_edges(examples[:1])


def test_local_features_exclude_agent_and_keep_first_and_followup_separate():
    from akasha_model.stride import localized

    class Clues:
        topic_weight = 0.0

        def predict(self, s):
            assert s != "never"
            return np.full(18, 0.2 if s == "first" else 0.8), np.ones(5) / 5

    thread = [dict(text="first", role="customer"), dict(text="never", role="agent")]
    base = [1.0] + [0.0] * 63
    x = localized(dict(thread=thread), base, Clues())
    np.testing.assert_allclose(x[64:76], 0.2)
    np.testing.assert_allclose(x[76:88], 0.0)
    thread.append(dict(text="next", role="customer"))
    y = localized(dict(thread=thread), base, Clues())
    np.testing.assert_allclose(y[76:88], 0.8)
    assert y[:64] == base
