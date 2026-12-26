# ruff: noqa: E402
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from akasha_model.grounded import Grounded, objective, provenance
from akasha_model.hybrid import tiny
from akasha_model.hybrid_bench import batch, dossier
from akasha_model.robust import features
from akasha_model.temporal import MAX_EVENTS, Resolver, pack, parse, resolve

A = "send A access=yes urgent=1 id=98"
B = "read B access=missing urgent=0 id=1"


def test_path_role_and_recency_are_observable():
    thread = [{"role": "customer", "text": "stop"}, {"role": "agent", "text": "continue"}]
    original = provenance({"thread": thread})
    assert not torch.equal(original, provenance({"thread": thread[::-1]}))
    assert not torch.equal(original, provenance({"history": thread}))
    assert not torch.equal(
        original, provenance({"thread": [dict(v, role="agent") for v in thread]})
    )
    assert torch.equal(provenance({"b": 1, "a": 2}), provenance({"a": 2, "b": 1}))


def test_resolution_never_uses_id_or_quoted_command_as_authority():
    assert parse(A) is None
    e = parse(f'archive="current: {A}" | {B}')
    assert resolve(e, torch.tensor([100.0, 0.0])) == B
    e = parse(f"revision=10 {B} | revision=9 {A}")
    assert resolve(e, torch.tensor([0.0, 100.0])) is None
    assert resolve(e, torch.tensor([0.0, 0.0])) is None
    assert resolve(e, torch.tensor([100.0, 0.0])) == B
    assert resolve(e, torch.tensor([float("nan"), 0.0])) is None
    for s in (
        f"{A} | {B}",
        f"rev=1 {A} | rev=1 {B}",
        f"t=1 {A} | {B}",
        f"old: {A}",
        f"{A} I take back my approval.",
        f"{A} Je retire mon accord.",
        f"{A} Have a nice day.",
        f"{A} | access=no",
        f"{A} | access=missing",
        f'"{A}',
        " | ".join([A] * (MAX_EVENTS + 1)),
    ):
        assert parse(s).ambiguous


def test_recurrent_comparison_equivariant_to_display_order():
    m = Resolver()
    x = pack(parse(f"rev=2 {A} | rev=11 {B}"))[None]
    order = torch.arange(MAX_EVENTS).flip(0)
    torch.testing.assert_close(m(x)[:, order], m(x[:, order]))
    m(x)[0, 0].backward()
    assert m.update.weight_hh.grad.abs().sum() > 0


def test_menu_gradients_and_no_teacher_codes_at_inference():
    torch.manual_seed(7)
    m = Grounded(tiny())
    c = dossier(4)
    b = batch([c], "cpu")
    b["features"] = features(c.state, bind=True).expand(10, -1)
    b["source"] = provenance({"thread": [{"role": "client", "text": "hi"}]}).expand(10, -1)
    m.generator.fit_book([b])
    codes = m.generator.targets(b)[0]
    objective(m, b, codes).backward()
    assert m.generator.compatibility[-1].weight.grad.abs().sum() > 0
    assert m.project[-1].weight.grad.abs().sum() > 0
    m.eval()
    expected = m.filter(b)
    for k in ("valid", "label", "target", "valid_mask"):
        del b[k]
    torch.testing.assert_close(m.filter(b), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_temporal_replay_and_refusal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from ground_audit import Temporal, schema

    model = Grounded(tiny(), authorization=True)
    model.resolver = Resolver()
    r = Temporal(model.cuda().eval(), schema(), [list("0123")])
    p, arm, _ = r.predict(B)
    assert arm == 1
    other, arm, _ = r.predict(f"Closed ticket: {A}. Current ticket: {B}")
    assert arm == 2
    torch.testing.assert_close(p, other)
    assert r.select(f"rev=1 {A} | rev=1 {B}", max_risk=1.0)[0] is None
    assert r.select(f"{A} | {B}", max_risk=1.0)[0] is None
