import json
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from akasha_model.ledger import INVOICE, SUPPORT, WIDTH, features, learn
from scripts.align_cases import SPLITS, generate


def templates():
    return [
        dict(workflow=k, questions=[dict(label=0, target=[1.0] + [0.0] * (n - 1)) for n in widths])
        for k, widths in ((INVOICE, (4, 4, 2, 2, 4)), (SUPPORT, (5, 5, 4, 2, 4)))
    ]


def test_scenario_audit_keeps_calibration_risk_and_test_separate():
    base = templates()
    original = deepcopy(base)
    seen = set()
    for part in SPLITS:
        rows = list(generate(base, part, 120))
        assert rows == list(generate(base, part, 120))
        assert sum(r["workflow"] == SUPPORT for r in rows) == 60
        for r in rows:
            key = json.dumps(r["context"], sort_keys=True)
            assert key not in seen
            seen.add(key)
            assert all(
                q["target"][q["label"]] == 1 and sum(q["target"]) == 1 for q in r["questions"]
            )
    assert base == original


def test_ledger_ignores_record_order_and_uses_resolved_invoice():
    ctx = dict(
        invoice=dict(id="new", total_usd=120, lines=[dict(qty=2)]),
        purchase_order=dict(total_usd=100, lines=[dict(qty=2)]),
        vendor_history=dict(prior_invoice_ids=["old"]),
    )
    base = features(ctx)
    assert len(base) == WIDTH
    assert features(dict(reversed(list(ctx.items())))) == base
    assert features(dict(ctx, metadata={"x": 1}, revisions=[dict(id="new")])) == base
    assert features(dict(ctx, invoice=dict(ctx["invoice"], id="old"))) != base
    assert features(dict(ctx, invoice=dict(ctx["invoice"], total_usd=100))) != base
    assert np.isfinite(features(dict(invoice={}, delivery=None))).all()


def test_agent_words_do_not_set_customer_intent():
    thread = [
        dict(role="customer", text="Question about an order."),
        dict(role="agent", text="Hello."),
    ]
    changed = deepcopy(thread)
    changed[-1]["text"] = "Cancel and refund today"
    assert features(dict(thread=thread)) == features(dict(thread=changed))
    changed[-1]["role"] = "customer"
    assert features(dict(thread=thread)) != features(dict(thread=changed))


def test_field_projection_tracks_option_order_and_supports_no_grad():
    torch = pytest.importorskip("torch")
    rows = list(generate(templates(), "train", 80))[1::2]
    choices = np.asarray(list(product(range(4), range(4), range(2), range(2), range(4))))
    with torch.no_grad():
        a = learn(rows, choices)
        b = learn(rows, choices[::-1].copy())
    assert a.shape == (WIDTH, len(choices)) and a.isfinite().all()
    torch.testing.assert_close(a, b.flip(1))


def test_folded_alignment_equals_explicit_mapping_and_preserves_donor():
    torch = pytest.importorskip("torch")
    from akasha_model.align import align_predictor
    from akasha_model.coadapt import CoAdapt

    torch.manual_seed(19)
    student = CoAdapt(2, True, False).eval()
    donor = CoAdapt(2, False, False).eval()
    layers = donor.net.first.project
    with torch.no_grad():
        layers[0].weight.uniform_(0.1, 1.3)
        layers[0].bias.normal_()
        layers[1].bias.normal_()
    before = deepcopy(donor.state_dict())
    x = torch.randn(180, 3, 384)
    y = x.flip(-1)
    mapping = align_predictor(student, donor, [(x[:100], y[:100]), (x[100:], y[100:])])
    probe = torch.randn(9, 3, 384)
    normalized = torch.nn.functional.layer_norm(probe.flatten(1), (1152,)).reshape_as(probe)
    mapped = (normalized @ mapping).flatten(1) * layers[0].weight + layers[0].bias
    original = layers[1](mapped)
    folded = student.net.first.project
    torch.testing.assert_close(
        folded[1](folded[0](probe.flatten(1))), original, atol=2e-5, rtol=1e-4
    )
    torch.testing.assert_close(donor.state_dict(), before)
    assert (normalized @ mapping - normalized.flip(-1)).square().mean() < 0.001
    with pytest.raises(ValueError, match="empty"):
        align_predictor(student, donor, [])
    with pytest.raises(ValueError, match="paired"):
        align_predictor(student, donor, [(x, y[1:])])
    with pytest.raises(ValueError, match="three"):
        align_predictor(student, donor, [(x[:, :2], y[:, :2])])
    with pytest.raises(ValueError, match="positive"):
        align_predictor(student, donor, [(x, y)], 0)


def test_large_binomial_tails_never_materialize_huge_float_coefficients():
    from akasha_model.risk_bound import upper

    assert upper(600, 1201, 0.5) == pytest.approx(0.5, abs=1e-12)
    alpha = 0.0125
    assert upper(0, 2000, alpha) == pytest.approx(1 - alpha ** (1 / 2000), abs=1e-12)
    assert upper(1499, 1500, alpha) == pytest.approx((1 - alpha) ** (1 / 1500), abs=1e-12)
    assert 0.9 < upper(1080, 1200, alpha) < 0.95


def test_case_level_role_risk_excludes_boundary_cases_and_fails_whole_history():
    from scripts.align_roles import evaluate
    from scripts.coadapt_events import histories

    a = (1, "issue", "A")
    b = (1, "issue", "B")
    train = [[a]] * 200 + [[b]]
    risk = [[(4, "issue", "A")]] * 150
    test = [[(7, "issue", "A"), (7, "issue", "B")]]
    # The crossing case contributes to neither training nor risk.
    result = evaluate([*train, [a, (4, "issue", "B")], *risk, *test], [0, 2, 3, 6, 9], histories)
    assert result["risk_cases"] == 150 and result["risk_errors"] == 0
    assert result["test_cases"] == result["accepted"] == result["errors"] == 1
