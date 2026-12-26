# ruff: noqa: E402
import pytest

torch = pytest.importorskip("torch")

from akasha_model.hybrid import Hybrid, save_hybrid, tiny
from akasha_model.hybrid_api import HybridScorer
from akasha_model.inference import decision_request_from_dict
from akasha_model.robust import ContextResidual, features
from akasha_model.selective import abstain, calibrate, confidence


def test_selective_coverage_and_invalid():
    scores = torch.arange(100) / 100
    threshold = calibrate(scores)
    assert (scores >= threshold).sum() == 95
    p = torch.tensor([[0.98, 0.02], [0.45, 0.55]])
    assert confidence(p).item() == pytest.approx(0.55)
    assert abstain(p, 0.6) and not abstain(p, 0.5)
    assert abstain(p * float("nan"), 0.5)
    for bad in ([], [float("nan")], [-0.2], [1.3]):
        with pytest.raises(ValueError):
            calibrate(bad)
    with pytest.raises(ValueError):
        abstain(p, 1.1)


def test_feature_prior_and_abstention(tmp_path):
    r = ContextResidual(32, filtered=True)
    r.fit_prior(["stable"] * 15 + ["rare"])
    assert r.gate.weight[features("stable")[0]] > r.gate.weight[features("rare")[0]]
    path = tmp_path / "filter.pt"
    m = Hybrid(tiny(), "filtered")
    save_hybrid(m, path)
    scorer = HybridScorer(path)
    req = decision_request_from_dict(
        dict(
            context="a",
            questions=[dict(id="move", type="choice", instructions="choose", options=["a", "b"])],
        )
    )
    ready = scorer.prepare(req)
    verifier = HybridScorer(path).prepare(req)
    assert not ready.predict("a", verifier=verifier).abstained
    with pytest.raises(ValueError):
        ready.predict("a", verifier=ready)
    for t in (0.0, 1.0):
        for result in (scorer.predict(req, threshold=t), ready.predict("a", threshold=t)):
            assert result.abstained == bool(t)
            assert bool(result.answers) != bool(t)


def test_sudoku_messages_and_digit_symmetry(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.sudoku.puzzle import UNITS, puzzle
    from examples.sudoku.refine import Refiner, digits

    model = Refiner()
    board, _ = puzzle(123)
    x = torch.tensor([digits(board)])
    p = torch.rand(2, 81, 9)
    totals = model.totals(p)
    for i, unit in enumerate(UNITS):
        for cell in unit:
            torch.testing.assert_close(totals[:, i // 9, cell], p[:, sorted(unit)].sum(1))
    out = model(x, 4)
    torch.testing.assert_close(model(x.repeat(2, 1))[-1][:1], out[-1])
    assert len(out) == 4 and torch.isfinite(out[-1]).all()
    assert not torch.equal(out[0], out[-1])
    reverse = model(torch.where(x == 0, 0, 10 - x))[-1]
    torch.testing.assert_close(reverse.flip(-1), out[-1], atol=1e-5, rtol=1e-5)
    assert (out[-1].argmax(-1)[x > 0] + 1 == x[x > 0]).all()


def test_field_binding_and_structured_parity():
    assert not torch.equal(features("previous=send"), features("previous=send", bind=True))
    assert features("previous=send", bind=True)[0] != features("send", bind=True)[0]
    assert features('field="one two three"', bind=True).count_nonzero() == 1
    state = {"memo": "previous=send"}
    assert torch.equal(features(state), features(state, bind=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sudoku_graph_refresh(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.sudoku.puzzle import next_cell, puzzle
    from examples.sudoku.refine import Refiner, ranker

    m = Refiner().eval().cuda()
    eager = ranker(m, 4)
    graph = ranker(m, 4, graph=True)
    for seed in (2, 1, 2):
        board, _ = puzzle(seed)
        _, i = next_cell(board)
        assert graph(board, i) == pytest.approx(eager(board, i), abs=1e-6)
