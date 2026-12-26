import gzip
import hashlib

import pytest

from scripts.cascade_data import HORIZON, example
from scripts.stream_data import archive


def test_incident_states_require_verified_archive(tmp_path):
    p = tmp_path / "log.xes.gz"
    text = """<log><trace><event><string key="concept:name" value="Accepted"/>
    <string key="lifecycle:transition" value="In Progress"/>
    <date key="time:timestamp" value="1970-01-01T00:00:01+00:00"/>
    <string key="identifier" value="unrelated"/></event></trace></log>"""
    p.write_bytes(gzip.compress(text.encode()))
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert list(archive(p, digest, True)) == [[(1, "Accepted In Progress")]]
    assert list(archive(p, digest)) == []
    with pytest.raises(ValueError):
        list(archive(p, "wrong"))


def test_short_observation_pads_past_only_and_respects_time_ties():
    events = [(1, "a"), (2, "b"), (3, "c"), (3, "d"), (6, "e")]
    cuts = (0, 2 * HORIZON)
    split, text, gaps, last, y = example(events, cuts, observation=3)
    assert split == 0 and last == "d"
    assert text == ("<start> then <start>", "a then b", "c then d")
    assert len(gaps) == 5 and y == ("e", "<none>")
    assert example(events, cuts) is None
    with pytest.raises(ValueError):
        example(events, cuts, observation=0)


def test_schedule_covers_tail_batches_exactly_once():
    pytest.importorskip("torch")
    from akasha_model.scaleup import schedule

    def rows(seed):
        return [(k, int(j)) for k, idx in schedule([17, 5, 11], seed, 4) for j in idx]

    assert rows(17) == rows(17) and rows(17) != rows(41)
    assert sorted(rows(17)) == [(k, j) for k, n in enumerate([17, 5, 11]) for j in range(n)]


def test_teacher_cannot_overrule_correct_anchor_in_distillation():
    torch = pytest.importorskip("torch")
    from akasha_model.scaleup import correction_weights, distill

    teacher = torch.tensor([[3.0, 0.0], [0.0, 3.0], [0.0, 3.0]])
    anchor = torch.tensor([[0.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    target = torch.tensor([0, 0, 1])
    w, win = correction_weights(teacher, anchor, target)
    assert win.tolist() == [True, False, False] and w[0] > 1 and w[1] == 0 and w[2] == 1
    scores = anchor.clone().requires_grad_()
    distill(scores, teacher, anchor, target, True).backward()
    assert scores.grad[0, 0] < 0 and scores.grad[1].abs().sum() == 0
    assert distill(scores, teacher, anchor, target, False).isfinite()


def test_bidirectional_update_handles_both_orders():
    torch = pytest.importorskip("torch")
    from akasha_model.associative import EventMemory
    from akasha_model.scaleup import counterfactual_loss

    class Memory:
        update = EventMemory.update
        opposite = torch.tensor([1, 0, 3, 2, 5, 4])

        def associate(self, x):
            return x, None

        def relation(self, x):
            return x

    a = torch.eye(6) * 10
    b = a[Memory.opposite]
    links = (torch.eye(4) * 10).expand(6, -1, -1).clone().requires_grad_()
    y = torch.arange(6)
    loss = counterfactual_loss(Memory(), a, b, links, y)
    assert loss < counterfactual_loss(Memory(), b, a, links, y)
    torch.testing.assert_close(loss, counterfactual_loss(Memory(), b, a, links, y ^ 1))
    loss.backward()
    assert links.grad.isfinite().all() and links.grad[:, 2].abs().sum() > 0


def test_process_cutoffs_are_local_and_fit_excludes_risk_labels():
    np = pytest.importorskip("numpy")
    from akasha_model.process_risk import predict_process, qualify

    x = np.ones((250, 3))
    ok = np.ones(len(x), dtype=bool)
    good = (x, ok)
    bad = (x, ~ok)
    w, cut = qualify({"a": (good, good), "b": (good, bad)})
    w2, _ = qualify({"a": (good, bad), "b": (good, good)})
    np.testing.assert_array_equal(w, w2)
    assert cut["a"][0] <= 1 and cut["b"][0] == 2
    assert (predict_process(x, w, 0, 2) >= cut["a"][0]).all()
    with pytest.raises(ValueError):
        predict_process(x, w, 2, 2)
