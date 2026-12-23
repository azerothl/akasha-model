from copy import deepcopy

import numpy as np
import pytest

from akasha_model.editions import EditionRanker
from akasha_model.pattern_risk import ERRORS, PatternFields, PatternRisk, design
from akasha_model.turns import BINS, Provenance, Speaker, indices


@pytest.mark.parametrize("large", [False, True])
def test_specialized_path_matches_parent_then_receives_gradients(large):
    torch = pytest.importorskip("torch")
    from akasha_model.coadapt import CoAdapt, field_loss

    torch.manual_seed(42)
    model = CoAdapt(2, large, True).eval()
    ids = torch.randint(0, 200, (4, 3, 32))
    options = torch.randint(0, 5, (6, 5))
    prior = torch.randn(4, 6)
    y = torch.tensor([2, 4, 0, 1])
    torch.nn.init.normal_(model.net.head.output[0].weight)
    if large:
        with pytest.raises(ValueError, match="reader"):
            model.decide(0, ids, options, prior)
        torch.nn.init.normal_(model.specialist.output[0].weight)

    def read(x, p):
        return p + x[:, :6]

    scores = model.decide(0, ids, options, prior, read)
    x = model.net.encoder(ids)
    torch.testing.assert_close(x, model.adapters[0](x))
    future = model(x)
    anchor = read(torch.cat((x.mean(1), x[:, 2] - x[:, 0]), 1), prior) if large else prior
    expected = model.net.head(0, x, future, anchor, options, False)[0]
    if large:
        expected = model.specialist(0, x, future, expected, options)[0]
    torch.testing.assert_close(scores, expected, atol=2e-5, rtol=1e-4)
    loss = field_loss(scores, options, y)
    order = torch.randperm(6)
    permuted = model.decide(
        0,
        ids,
        options[order],
        prior[:, order],
        read if not large else lambda x, p: p + x[:, :6][:, order],
    )
    torch.testing.assert_close(permuted, scores[:, order])
    torch.testing.assert_close(loss, field_loss(permuted, options[order], order.argsort()[y]))
    loss.backward()
    assert model.adapters[0].up.weight.grad.abs().sum() > 0
    assert model.adapters[1].up.weight.grad is None
    assert model.transition.out.weight.grad.abs().sum() > 0


def test_pattern_prefix_has_exact_joint_probability():
    rng = np.random.default_rng(42)
    inputs = (rng.random(7), rng.random((7, 5)), np.eye(3)[np.arange(7) % 3])
    x, local = design(*inputs)
    risk = PatternRisk(rng.normal(size=(x.shape[1], 15)), rng.normal(size=(local.shape[1], 15)))
    p = risk.distribution(*inputs)
    np.testing.assert_allclose(p.sum(1), 1)
    field, joint = risk.predict(*inputs)
    policy = PatternFields(risk)
    scores = policy.predict(*inputs)
    np.testing.assert_allclose(scores.min(1), joint)
    assert (policy.emit(np.zeros_like(field), scores) == -1).all()
    for i, order in enumerate(np.argsort(-field, axis=1)):
        for j, k in enumerate(order):
            safe = ERRORS[:, order[: j + 1]].sum(1) == 0
            assert scores[i, k] == pytest.approx(p[i, safe].sum())
    np.testing.assert_allclose(scores[0], policy.predict(*(v[:1] for v in inputs))[0])
    with pytest.raises(ValueError):
        design(inputs[0], inputs[1][:, :4], inputs[2])


def test_pair_risk_fits_simultaneous_errors_in_no_grad():
    torch = pytest.importorskip("torch")
    x = (np.full(60, 0.5), np.full((60, 5), 0.7), np.ones((60, 1)))
    correct = np.ones((60, 5), bool)
    correct[::2, :2] = False
    with torch.no_grad():
        risk = PatternRisk.fit((*x, correct), (*x, correct))
    p = risk.distribution(*x)
    assert np.isfinite(p).all()
    assert (p[:, 3] > p[:, 1] + p[:, 2]).all()
    assert (p[:, 0] > 0.3).all()


def test_masked_speaker_and_explicit_roles_preserve_inputs():
    assert indices("@somebody Help 123 https://example.net ^zz") == indices("help")
    w = np.zeros(BINS + 1)
    w[0] = -1
    w[indices("help")] = 4
    sp = Speaker(w)
    filterer = Provenance(EditionRanker(np.zeros(7), {}), sp)
    a = dict(text="help", timestamp=1)
    b = dict(text="help!", timestamp=2)
    c = dict(text="help", timestamp=3, role="agent")
    for messages in ([a, b, c], [a, c, b]):
        row = {"context": {"thread": messages}}
        old = deepcopy(row)
        assert filterer.filter(row)["context"]["thread"][-1] == b
        assert row == old
    assert sp.select([a, a]) is None
    assert sp.select([a, dict(text="help")]) is None
    assert sp.select([dict(text="help", timestamp=float("nan"))]) is None
    assert sp.select([dict(text="thanks", role="customer"), c | {"timestamp": 2}]) is None
    assert sp.select([dict(text="thanks", role="customer")]) == 0


def test_support_cutoff_excludes_missing_roots_cycles_and_straddlers():
    from scripts.coadapt_source import split

    data = {str(i): ("", i, [], True) for i in range(10)}
    data.update(a=("1", 9, [], False), b=("no-root", 1, [], True), c=("c", 1, [], True))
    train, test, dropped, cutoff = split(data)
    assert (len(train), len(test), dropped, cutoff) == (7, 2, 1, 8)
    assert max(t[0] for group in train for t in group) < cutoff
    assert min(t[0] for group in test for t in group) >= cutoff


def test_role_fit_learns_from_hashed_bags():
    pytest.importorskip("torch")
    sp = Speaker.fit([(indices("customer"), True), (indices("staff"), False)] * 10)
    assert sp.confidence(indices("staff")) < 0.5 < sp.confidence(indices("customer"))


def test_xes_utc_and_explicit_offsets_refer_to_the_same_instant():
    from scripts.cascade_data import xes_timestamp

    utc = xes_timestamp("2017-01-01T00:00:00.125Z")
    assert utc == 1483228800.125
    assert utc == xes_timestamp("2017-01-01T02:00:00.125+02:00")
    assert utc == xes_timestamp("2016-12-31T19:00:00.125-05:00")
    with pytest.raises(ValueError):
        xes_timestamp("invalidZ")


def test_ambiguous_role_history_strips_labels_and_future_events(tmp_path):
    import gzip
    import hashlib

    from scripts.coadapt_events import cases, evaluate, histories

    path = tmp_path / "trace.xes.gz"
    rows = [
        ("01", "request by EMPLOYEE", "EMPLOYEE"),
        ("01", "pending", "MISSING"),
        ("02", "approve by STAFF", "STAFF"),
    ]
    content = "".join(
        f'<event><string key="concept:name" value="{action}"/><string key="org:role" value="{role}"/><date key="time:timestamp" value="2017-01-{day}T00:00:00Z"/></event>'
        for day, action, role in rows
    )
    path.write_bytes(gzip.compress(f"<log><trace>{content}</trace></log>".encode()))
    with pytest.raises(ValueError):
        list(cases(path, "invalid"))
    (events,) = cases(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert list(histories(events)) == [
        ("request", (), "EMPLOYEE"),
        ("approve", (("pending", "request"),), "STAFF"),
    ]
    assert list(histories([events[1], events[0], events[2]])) == list(histories(events))
    # A trace spanning the two cohorts must never contribute samples to either.
    data = [
        [(1, "review", "A")],
        [(1, "review", "B")],
        [(1, "other", "C"), (7, "review", "C")],
        [(7, "review", "A")],
    ]
    result = evaluate(data, [0, 3, 4, 6, 9])
    assert (result["train_cases"], result["test_cases"], result["ambiguous"]) == (2, 1, 1)


def test_partial_risk_order_handles_ties_and_rejects_bad_labels():
    pytest.importorskip("torch")
    x = (np.array([0.3]), np.full((1, 5), 0.7), np.ones((1, 1)))
    raw, local = design(*x)
    risk = PatternRisk(np.zeros((raw.shape[1], 15)), np.zeros((local.shape[1], 15)))
    policy = PatternFields(risk, 0.2)
    scores = policy.predict(*x)
    np.testing.assert_allclose(scores, [[0.5, 0.25, 0.125, 0.0625, 0.03125]])
    np.testing.assert_array_equal(policy.emit(np.arange(5)[None], scores), [[0, 1, -1, -1, -1]])
    bad = (*x, np.zeros((1, 5)))
    with pytest.raises(ValueError, match="boolean"):
        PatternRisk.fit(bad, bad)
