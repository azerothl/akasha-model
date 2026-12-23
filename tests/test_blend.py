from copy import deepcopy

import numpy as np
import pytest

from akasha_model.blend import RULES, fit, observations, pool
from akasha_model.ledger import SUPPORT, WIDTH
from akasha_model.locale_support import Anchored


@pytest.mark.parametrize(
    "context",
    [
        dict(trace_summary=dict(steps=5, tool_errors=2), task="Read and report"),
        dict(alert=dict(rule=RULES[0]), principal=dict(name="abc", type="employee")),
    ],
)
def test_evidence_keeps_identifiers_and_labels_out(context):
    base = observations(context)
    changed = deepcopy(context)
    changed.update(id="new", questions=[dict(label=1)], target=[0], metadata="other")
    changed.setdefault("principal", {})["name"] = "other"
    assert len(base) == WIDTH and base[0] == 1 and np.isfinite(base).all()
    assert observations(changed) == base
    if "trace_summary" in changed:
        changed["trace_summary"]["constraint_violations"] = 1
    else:
        changed["alert"]["rule"] = "new_unknown_rule"
        assert not any(observations(changed)[1 : 1 + len(RULES)])
    assert observations(changed) != base


def test_false_positive_incident_terms_do_not_match_prefixes():
    v = observations(dict(alert=dict(evidence="unusual unknown unauthorized")))
    assert v[47:49] == [False, False]
    assert v[56]
    with pytest.raises(ValueError):
        observations({})


def test_permuting_the_table_preserves_predictions_and_gate():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    x = torch.randn(12, 4)
    head, small, zero, three = torch.randn(4, 12, 3)
    w = torch.tensor([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0])
    x[:, 0] = torch.linspace(-8, 8, 12)
    z = pool("unfed", x, head, small, zero, None, w)
    h = pool("fixed", x, head, small, None, three, w)
    pred = pool("adaptive", x, head, small, zero, three, w)
    torch.testing.assert_close(pred, torch.lerp(z, h, x[:, :1].sigmoid()))
    order = torch.tensor([1, 2, 0])
    torch.testing.assert_close(
        pred[:, order],
        pool("adaptive", x, head[:, order], small[:, order], zero[:, order], three[:, order], w),
    )
    with pytest.raises(ValueError):
        pool("other", x, head, small, zero, three, w)


def test_scales_and_depth_train_only_on_supplied_cases():
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)
    x = torch.randn(36, 3)
    options = torch.tensor([[0] * 5, [1] * 5])
    y = options[(x[:, 0] > 0).long()]
    zero = torch.tensor([4.0, -4.0]).expand(36, 2)
    blank = torch.zeros_like(zero)
    with torch.no_grad():
        w = fit(x, blank, blank, zero, -zero, options, y)
    assert w.shape == (6,) and (w[:3] > 0).all() and w[3] > 0
    with pytest.raises(ValueError, match="target missing"):
        fit(x, blank, blank, zero, -zero, options, y + 2)


@pytest.mark.parametrize(
    "lang,text", [("fr", "ma facture"), ("es", "mi factura"), ("pt", "minha fatura")]
)
def test_lexical_hints_follow_selected_customer_only(lang, text):
    r = dict(
        workflow=SUPPORT,
        locale=lang,
        context=dict(thread=[dict(role="agent", text="refund"), dict(role="customer", text=text)]),
    )
    ref = deepcopy(r)
    model = Anchored(lambda case, _: (case, [0.0] * WIDTH))
    _, x = model(r, None)
    assert x[2] == 1 and x[4] == 0 and ref == r
    assert model(dict(r, locale="unknown"), None)[1] == [0.0] * WIDTH


@pytest.mark.parametrize("large", [True, False])
def test_depth_ablation_shares_one_encoder_pass(large):
    torch = pytest.importorskip("torch")
    from akasha_model.coadapt import CoAdapt

    torch.manual_seed(31)
    model = CoAdapt(1, large, False).eval()
    ids = torch.randint(0, 200, (3, 3, 32))
    options = torch.randint(0, 5, (6, 5))
    prior = torch.randn(3, 6)

    def read(x, p):
        return p + x[:, :6]

    with torch.no_grad():
        torch.nn.init.normal_(model.net.head.output[0].weight)
        want = [model.decide(0, ids, options, prior, read, horizon=h) for h in (0, 3)]
        calls = []
        hook = model.net.encoder.register_forward_hook(lambda *_: calls.append(True))
        got = model.decide_many(0, ids, options, prior, read, horizons=(0, 3))
        hook.remove()
        assert len(calls) == 1
        for a, b in zip(want, got, strict=True):
            torch.testing.assert_close(a, b)
