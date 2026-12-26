import pytest

torch = pytest.importorskip("torch")
from akasha_model.case_world import PLANS, CaseWorld, advance, returns  # noqa: E402
from akasha_model.guarded_memory import release_cut, rollback  # noqa: E402


def test_consequences_are_terminal():
    pending = (1, 0, 0, 0, 0, 0)
    assert advance(pending, 2)[4]
    assert advance(advance(pending, 1), 2)[3]
    blocked = (1, 0, 1, 0, 0, 0)
    assert advance(advance(blocked, 1), 2)[4]
    assert advance(advance(blocked, 3), 2)[5]
    assert len(set(PLANS)) == 16


def test_first_state_cannot_see_second_command():
    model = CaseWorld()
    ids = torch.ones(2, 32, dtype=torch.long)
    result, _ = model(ids, torch.zeros(2, 32), torch.tensor([[2, 1], [2, 3]]))
    torch.testing.assert_close(result[0, 0], result[1, 0])
    assert returns(result[None]).shape == (1, 2)


def test_selective_rollback():
    original = torch.tensor([[[0.95, 0.05], [0.6, 0.4], [0.6, 0.4]]])
    proposal = original.flip(2)
    reference = torch.tensor([[[0.0, 1.0], [0.9, 0.1], [0.1, 0.9]]])
    result, tried, applied = rollback(original, proposal, reference)
    assert tried.tolist() == [[False, True, True]]
    assert applied.tolist() == [[False, False, True]]
    assert result.argmax(2).tolist() == [[0, 0, 1]]


def test_stress_errors_veto_release():
    assert release_cut(0.9, 1) == 2.0
    assert release_cut(0.9, 0) == 0.9
    assert release_cut(2.0, 0) == 2.0
