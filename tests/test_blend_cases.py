import pytest

from akasha_model.risk_bound import upper
from scripts import blend_data
from scripts.blend_cases import CUTS, DAY, cohort, loan, unique


def test_one_prefix_at_tied_timestamp_and_no_future_in_bank():
    def trace(i, activity):
        start = CUTS[i] + DAY
        return [(start + k, str(k)) for k in range(4)] + [
            (start + 3, "O_SENT"),
            (start + 4, activity),
            (start + 5, "end"),
        ]

    train, test = trace(0, "A_DECLINED"), trace(3, "late")
    split, history, target = loan(train)
    assert split == 0 and target == 5
    assert history == loan(trace(0, "other"))[1]
    assert loan(train[:3] + [train[4], train[3]] + train[5:]) == loan(train)
    rows, bank = cohort("loans", [test, train], None)
    assert bank == ["A_DECLINED then end"] and [r[1] for r in rows] == [0, 3]
    assert loan([(CUTS[1] - 7 * DAY, str(k)) for k in range(4)]) is None
    assert loan(test[:3]) is None


def test_distinct_held_support_requests_and_unmodified_splits():
    data = [(0, "EXAMPLE   query", 1), (1, "example query", 1), (1, "unseen", 2), (1, "unseen ", 2)]
    train, test = list(unique(data, True))
    assert train[0] != 3 and test == (3, "unseen", 2)
    assert list(unique(data, False)) == list(unique(data, False))


def test_per_workflow_zero_error_requirements():
    assert upper(0, 25, 0.05 / 16) > 0.20
    assert upper(0, 112, 0.05 / 16) > 0.05 >= upper(0, 113, 0.05 / 16)


def test_pinned_inputs_refuse_unverified_files(tmp_path, monkeypatch):
    monkeypatch.setattr(blend_data, "ROOT", tmp_path)
    for k, (_, rev, path, digest) in blend_data.FILES.items():
        assert len(rev) == 40 and len(digest) == 64 and path.endswith(".parquet")
        (tmp_path / (k + ".parquet")).write_bytes(b"bad")
        with pytest.raises(ValueError, match="unexpected"):
            blend_data.file(k)
