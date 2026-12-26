from copy import deepcopy

import numpy as np
import pytest

from akasha_model.dialogue import Dialogue, normalize
from akasha_model.dispatch import facts, fit_gain, select
from akasha_model.ledger import SUPPORT
from akasha_model.turns import BINS, Speaker
from scripts.dispatch_outcomes import DAY, WINDOW, example


def test_routes_before_inference_keep_branch_and_horizon_separate():
    x = np.array([[1, -1], [1, 1]] * 40)
    gains = np.array([[1, 0, 0], [0, 1, 0]] * 40)
    w = fit_gain(x, gains, [0, 0.003, 0.012])
    np.testing.assert_allclose(
        w, fit_gain(x, gains + np.arange(80)[:, None], [0, 0.003, 0.012]), atol=1e-12
    )
    model = {"route": w, "small": np.array([[2, 1, 0, 0], [0, 0, 0, 0]])}
    assert select(SUPPORT, x[0], model, "dynamic") == "head"
    assert select(SUPPORT, x[1], model, "routed") == "small3"
    assert select(SUPPORT, x[1], model, "dynamic") == "small0"
    assert select(SUPPORT, x[0], model, "adaptive_small") == "small0"
    assert select("security_incidents", [], {}, "head_large") == "large3"
    assert select("agent_trace_observability", [], {}, "head_small") == "small3"
    assert select(SUPPORT, [], {}, "head_small") == "head"
    with pytest.raises(ValueError):
        fit_gain(x[:1], gains, [0, 0, 0])


@pytest.mark.parametrize(
    "task,size", [("agent_trace_observability", 11), ("security_incidents", 10), (SUPPORT, 64)]
)
def test_facts_ignore_supervision_and_tolerate_missing_optional_context(task, size):
    row = dict(workflow=task, context={})
    f = facts(row)
    assert len(f) == size and f[0] == 1
    assert facts(dict(row, id=33, questions=[{"label": 2}], context={"metadata": {}})) == f


def fit_dialogue():
    messages = [dict(role=r, text="...") for r in ("customer", "agent", "customer")]
    return Dialogue.fit(Speaker(np.zeros(BINS + 1)), [{"context": {"thread": messages}}] * 100)


def test_dialogue_orders_all_turns_but_never_overwrites_known_speaker():
    from akasha_model.editions import EditionRanker

    model = fit_dialogue()
    msgs = [dict(timestamp=t, text=str(t)) for t in (3, 1, 2, 0)]
    source = deepcopy(msgs)
    result = model.resolve(msgs)
    assert [m["role"] for m in result] == ["customer", "agent", "customer", "agent"]
    row = {"context": {"thread": msgs}}
    kept = model.filter(row, EditionRanker(np.zeros(1), {}))["context"]["thread"]
    assert kept == [
        dict(text=str(i), role=r) for i, r in enumerate(("customer", "agent", "customer"))
    ]
    assert msgs == source
    msgs[1]["role"] = "customer"
    assert model.resolve(msgs)[1]["role"] == "customer"
    assert model.resolve([{"text": "a", "role": "agent"}])[0]["role"] == "agent"


@pytest.mark.parametrize("bad", [1, None, np.nan, True, "2", float("inf")])
def test_unresolved_timestamps_are_not_broken_by_input_order(bad):
    model = fit_dialogue()
    msgs = [dict(timestamp=1, text="a"), dict(timestamp=bad, text="b")]
    assert model.resolve(msgs) is model.resolve(msgs[::-1]) is None


def test_lexicon_is_optional_and_preserves_input():
    m = {"text": "Mon colis, merci !"}
    assert normalize(m) is m and normalize(dict(m, lang="pt"))["text"] == m["text"]
    assert normalize(dict(m, lang="fr"))["text"] == "my parcel, thanks !"
    assert normalize(dict(text="Mi factura", lang="es"))["text"] == "my invoice"


@pytest.mark.parametrize("large", [True, False])
def test_short_graph_agrees_with_recurrent_prefix_and_skips_later_layers(large):
    torch = pytest.importorskip("torch")
    from akasha_model.coadapt import CoAdapt

    model = CoAdapt(2, large, False).eval()
    torch.nn.init.normal_(model.transition.out.weight)
    x = torch.randn(5, 3, 384)
    full = model.horizons(x)
    transitions = []
    handle = model.transition.register_forward_hook(lambda *_: transitions.append(1))
    try:
        for h in range(4):
            transitions.clear()
            out = model.forecast(x, h)
            assert len(transitions) == max(h - 1, 0)
            expected = torch.zeros_like(x[:, 0])
            for j in range(h):
                expected += 0.5**j * full[:, j]
            torch.testing.assert_close(out, torch.nn.functional.normalize(expected, dim=-1))
        with pytest.raises(ValueError):
            model.forecast(x, 4)
    finally:
        handle.remove()


def test_process_windows_are_disjoint_ignore_roles_and_never_see_the_future():
    cuts = [0, 20 * DAY, 40 * DAY]
    events = [(0, "prefix", "id1"), (2, "b", None), (2, "a", None), (2, "c", None)]
    future = [
        (3, "declaration rejected", None),
        (4, "declaration final_approved", None),
        (2 + WINDOW, "payment handled", None),
    ]
    part, x, y = example(events + future, cuts)
    assert part == 0 and y == 31
    assert x == example(events[:1] + events[:0:-1], cuts)[1]
    assert example(events + [(WINDOW + 3, "payment handled", None)], cuts) == (0, x, 0)
    assert example(events[:2], cuts) is None
    assert example(events, [0, 2 + WINDOW, 40 * DAY]) is None
    assert example([(t + 20 * DAY, a, "hidden") for t, a, _ in events + future], cuts) == (1, x, y)


def test_adjacent_role_fit_uses_only_training_messages():
    from akasha_model.dialogue import adjacent_dialogue

    speaker = Speaker(np.zeros(BINS + 1))
    seq = [
        dict(text="My first request needs your help.", role="customer"),
        dict(text="Can you give us the reference?", role="agent"),
        dict(text="Number 123.", role="customer"),
    ]
    train = [{"context": {"thread": seq}}] * 12
    before = deepcopy(train)
    trained = adjacent_dialogue(speaker, train)
    assert train == before
    assert np.isfinite(trained.turn_weights).all()
    assert trained.step[1, 1] > fit_dialogue().step[1, 1]
    assert trained.resolve(seq) == seq
    with pytest.raises(ValueError):
        adjacent_dialogue(speaker, [])
