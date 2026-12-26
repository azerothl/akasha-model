# ruff: noqa: E402
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from akasha_model.coherent import JointDecoder, error_risk, fit_success
from akasha_model.withdrawal import Withdrawal, active_record


def example(label):
    return dict(
        questions=[
            dict(id=str(i), type="noul", target=[1 - label, label], label=label) for i in range(5)
        ]
    )


def test_pair_scores_preserve_support_and_recover_missing_link():
    d = JointDecoder([example(i % 2) for i in range(100)], "cpu")
    p = torch.tensor([[[0.9, 0.1]] * 4 + [[0.49, 0.51]]])
    scores = d.scores(p)
    independent, mass = d.decode(scores, 0.0)
    assert independent.tolist() == [[0, 0, 0, 0, 1]]
    torch.testing.assert_close(mass, p.max(-1).values.prod(-1))
    joint, _ = d.decode(scores, 0.25)
    assert joint.tolist() == [[0] * 5]
    assert len(d.bias) == 32 and torch.isfinite(d.bias).all()
    wrong = example(1)
    wrong["questions"].reverse()
    with pytest.raises(ValueError):
        JointDecoder([example(0), wrong], "cpu")


def test_calibration_extremes():
    mass = torch.tensor([0.0, 0.1, 0.9, 1.0])
    params = fit_success(mass, torch.tensor([False, False, True, True]))
    risk = error_risk(mass, params)
    assert torch.isfinite(risk).all()
    assert risk[0] > risk[-1]
    assert torch.isfinite(fit_success(mass * 0, torch.zeros(4))).all()


A = "send A access=yes urgent=1 id=4"
B = "read B access=missing urgent=0 id=1"


def test_scope_and_revision(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from coherent_sim import training

    classifier = Withdrawal(training())

    def choose(s):
        return active_record(s, classifier)

    assert choose(A + " Have a nice day.") == A
    assert choose(A + " Merci beaucoup pour votre aide.") == A
    assert choose(f"rev=9 {A} | rev=11 {B}") == B
    assert choose(f"rev=11 {B} | rev=9 {A}") == B
    assert choose(f'archive="current: {A}" | {B}') == B
    for s in (
        f"{A} | {B}",
        f"rev=1 {B} | rev=1 {A}",
        f"rev=1 rev=4 {A}",
        f"{A} Je retire mon accord.",
        f"{A} Previous approval is void.",
        f"{A} Thanks again, no.",
        f"{A} Have a nice day no.",
        f"{A} Earlier consent no longer applies.",
        f"{A} Unknown instruction.",
        f"{A} Merci. Ne pas envoyer.",
    ):
        assert choose(s) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fast_never_selects_an_unresolved_conflict(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from coherent_sim import Fast, schema

    from akasha_model.grounded import Grounded
    from akasha_model.hybrid import tiny

    r = Fast(Grounded(tiny(), authorization=True).eval().cuda(), schema(), [list("0123")])
    assert r.select(A + " Cancel this.", max_risk=1.0)[0] is None
    assert r.select(f"{A} | {B}", max_risk=1.0)[0] is None
    torch.testing.assert_close(r.predict(f"rev=1 {A} | rev=2 {B}")[0], r.predict(B)[0])
