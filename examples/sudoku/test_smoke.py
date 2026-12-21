import pytest

from examples.sudoku.puzzle import puzzle, solve, validate


def test_unique_and_legal():
    board, answer = puzzle(123)
    validate(answer)
    assert board.count(".") >= 45
    assert solve(board, limit=2)[0] == [answer]
    assert solve(board, lambda b, i: list(range(9)))[0] == [answer]
    assert len(solve("." * 81, limit=2)[0]) == 2
    with pytest.raises(ValueError):
        solve("11" + "." * 79)
    with pytest.raises(ValueError):
        solve("123")
