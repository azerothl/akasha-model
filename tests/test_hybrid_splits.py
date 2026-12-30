"""Audit what is actually presented to V0–V5, independently of numeric row keys."""

# ruff: noqa: E402 -- torch is optional
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from akasha_model import hybrid_bench as bench
from akasha_model.hybrid_codes import semantic_key
from scripts.compare_hybrid import results


def test_family_ownership_across_fit_selection_and_test():
    train, cal, test = bench.pilot_cases()
    assert [len(train), len(cal), len(test)] == [128, 64, 128]
    assert bench.pilot_cases() == (train, cal, test)
    assert bench.pilot_metadata("cpu", 160)["split_sha256"] == (
        "b550abe96d6bfe338266e61241c1164a15b81ab5ffd1779014affca60d9bdf9b"
    )
    owners = {}
    seen = set()
    parts = (train, cal[:24], cal[24:48], cal[48:], test)
    for part, rows in enumerate(parts):
        assert len({c.family for c in rows}) == (8, 3, 3, 2, 8)[part]
        assert sum(c.valid[0][3] for c in rows) == len(rows) // 4
        assert sum(c.veto for c in rows) == len(rows) // 4
        b = bench.batch(rows, "cpu")
        lengths = b["token_budget"]
        assert torch.equal(lengths[:, ::2], lengths[:, 1::2])
        for i, c in enumerate(rows):
            assert c.state not in seen and "id=" not in c.state
            seen.add(c.state)
            action, file, _ = c.state.split(" ", 2)
            files = bench.questions(c)[1]["options"]
            assert files[c.valid[0][1]] == file
            assert c.family == (action, tuple(sorted(files)))
            # Even swapping the correct answer or changing the permission
            # must not put this action with either file into another split.
            for candidate in files:
                assert owners.setdefault((action, candidate), part) == part
            for view in range(2):
                row = 10 * i + 2 + view
                assert b["option_order"][row, :2].tolist() == [view, 1 - view]
                for pos in range(2):
                    key = semantic_key("choice", files[pos ^ view])
                    assert torch.equal(key, b["keys"][row, pos])
    assert len(owners) == 48
    assert len(seen) == 320
    timed = bench.timing_cases(test)[5:]
    assert len(timed) == len(set(timed)) == 64
    assert set(Counter(c.family for c in timed).values()) == {8}


def test_cross_partition_family_fails_before_fit(monkeypatch):
    make = bench.dossier

    def substitute(key):
        if key == 152:
            return replace(make(key), family=make(128).family)
        return make(key)

    monkeypatch.setattr(bench, "dossier", substitute)
    with pytest.raises(ValueError, match="crosses partitions"):
        bench.pilot_cases()


def test_resample_paired_families_once():
    cases = bench.pilot_cases()[-1]
    delta = bench.family_scores(cases, np.array([1.0, -0.5] * 64))
    assert delta.tolist() == [0.25] * 8
    assert bench.paired(delta) == [0.25] * 3
    with pytest.raises(ValueError):
        bench.family_scores(cases, np.ones(127))


@pytest.mark.parametrize("change", [{"steps": 1}, {"test_keys": []}, {"split_sha256": "stale"}])
def test_reject_misaligned_run(tmp_path, change):
    row = {**bench.pilot_metadata("cuda", 160), **change}
    (tmp_path / "v0.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="incompatible"):
        results(tmp_path)


def test_historical_overlap_is_not_in_the_new_split():
    train, cal, test = (
        [bench.legacy_dossier(k).state.split(" id=")[0] for k in keys]
        for keys in bench.SPLITS.values()
    )
    assert sum(state in train for state in test) == 117
    assert sum(state in train + cal for state in test) == 125
    assert len(set(test)) == 43


def test_risk_pools_deliveries_and_treats_no_delivery_as_undefined():
    from scripts.compare_hybrid import delivered_summary

    key = ("0.0", "0.5", "0.7", "0.9")
    raw = {"fields": [1.0] * 5, "risk": dict.fromkeys(key, [1.0, 0.5])}
    few = {**raw, "delivered_fields": [0.25] * 5, "delivered_risk": dict.fromkeys(key, [0.25, 0.0])}
    zero = {**raw, "delivered_fields": [0.0] * 5, "delivered_risk": dict.fromkeys(key, [0, None])}
    fields, points = delivered_summary([raw, few, zero])
    assert fields.tolist() == [1.25 / 3] * 5
    assert points == [(1.25 / 3, 0.4)] * 4
    assert delivered_summary([zero])[1] == [(0.0, None)] * 4


def test_exact_oracle_can_be_withheld_by_the_host():
    test = bench.pilot_cases()[-1]
    b = bench.batch(test, "cpu")
    targets = bench.canonical(b["target"], b).view(-1, 5, 2, 5)[:, :, 0]
    rows = [bench.assess(c, p) for c, p in zip(test, targets, strict=True)]
    assert sum(c.valid[0][3] for c in test) == 32
    assert all(r["exact"] and not r["conflict"] and not r["false_ready"] for r in rows)
    # Three read families x two files x two urgencies. The target splits
    # probability equally between equivalent tools, below the 0.55 minimum.
    assert sum(len(c.valid) == 2 for c in test) == 12
    assert sum(r["ready"] for r in rows) == 20


@pytest.mark.parametrize("variant, depth", [("v2", 2), ("v4", 1)])
def test_forced_adaptive_and_matched_fixed_logits_agree_for_every_file_pair(variant, depth):
    from akasha_model.hybrid_adaptive import Policy, adaptive
    from akasha_model.hybrid_policy_bench import requests

    model = bench.Hybrid(bench.tiny(), variant, depth).eval()
    b = requests(bench.pilot_cases()[-1][::16], "cpu")
    with torch.inference_mode():
        fixed = model(b)
        actual, passes, stop = adaptive(
            model,
            b,
            5,
            Policy("conflict", 0),
            torch.ones(2, 3),
            lambda p: torch.ones(len(p), dtype=torch.bool),
            clock=lambda: 0.0,
        )
    assert stop.all() and (passes == 2).all()
    torch.testing.assert_close(actual, fixed)
