# ruff: noqa: E402 -- skip torch imports on Path A
import pytest

torch = pytest.importorskip("torch")
from akasha_model.hybrid_world import cohort, fit, forecast, measure, reconcile, transition


def test_counterfactuals():
    assert transition(3, 2) == 7 and transition(3, 3) == 1
    model = fit(cohort(range(128)), "action")
    assert forecast(model, torch.tensor([3, 3]), [torch.tensor([2, 3])]).argmax(-1).tolist() == [
        7,
        1,
    ]
    assert reconcile(7, 1) == (1, True)
    with pytest.raises(ValueError):
        forecast(model, torch.tensor([3]), [torch.tensor([2])] * 5)
    test = cohort(range(128, 192))
    assert measure("oracle", test)[4]["error"] == 0
    assert measure(model, test)[1]["error"] < measure("unchanged", test)[1]["error"]
