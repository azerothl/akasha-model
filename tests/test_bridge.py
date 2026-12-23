from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from akasha_model.bridge import NEW, WorkflowRisk, fit_policy, select
from akasha_model.dialogue import Dialogue
from akasha_model.ledger import GROUPS, SUPPORT
from akasha_model.locale_support import SIZE, Language, tokens
from akasha_model.turns import BINS, Speaker
from scripts.bridge_data import FILES, SHA256, translated, verify


def test_manifest_covers_all_pinned_assets_and_rejects_modified_content():
    expected = set()
    for k, (_, revision, paths) in FILES.items():
        assert len(revision) == 40
        for path in paths:
            expected.add(k + "/" + Path(path).name)
    assert set(SHA256) == expected
    with pytest.raises(ValueError):
        verify("sid", "train.csv", b"irrelevant")


def example():
    row = dict(
        id="id1",
        workflow=SUPPORT,
        context=dict(thread=[dict(role="customer", text="help")]),
        questions=[dict(id="flag", type="noul", target=[0.5, 0.5], label=1)],
    )
    view = dict(
        id="id1",
        workflow=SUPPORT,
        language="es",
        state=dict(thread=[dict(role="cliente", text="ayuda")]),
        gold={"flag": dict(label="false", probabilities={"false": 0.5, "true": 0.5})},
    )
    return row, view


def test_preserve_official_label_on_equal_probabilities_and_normalize_speaker():
    row, view = example()
    original = deepcopy(view)
    localized, ties = translated(row, view, "es")
    assert view == original and ties == 1
    assert localized["questions"][0]["label"] == 1
    assert localized["context"]["thread"] == [dict(text="ayuda", role="customer")]
    with pytest.raises(ValueError, match="unmatched"):
        translated(row, dict(view, id="other"), "es")
    with pytest.raises(ValueError, match="unmatched"):
        translated(row, view, "pt")
    view["gold"]["flag"]["probabilities"] = {"false": 0.1, "true": 0.9}
    with pytest.raises(ValueError, match="distribution"):
        translated(row, view, "es")
    row["questions"][0]["target"] = [0.1, 0.9]
    with pytest.raises(ValueError, match="label"):
        translated(row, view, "es")


def test_depth_does_not_change_base_and_cautious_policy_keeps_near_ties():
    gain = np.array([0.22, 0.11, 0.08, 0.19, 0.04, 0.5, 0.13, 0.2, 0.17])
    assert select(SUPPORT, "learned", gain) == 7
    assert select(SUPPORT, "stopped", gain) == 5
    assert select(SUPPORT, "cautious", gain) == 8
    gain[-1] = 100
    assert all(select("security_incidents", k, gain) < 8 for k in NEW)
    assert all(select(SUPPORT, k, gain) == 8 for k in NEW)
    assert select("security_incidents", "skip", gain) == 0
    with pytest.raises(ValueError):
        select(SUPPORT, "invalid", gain)


def test_oof_cost_prefers_skip_on_equal_utility():
    x = np.array([[1.0, -1], [1.0, 1]] * 8)
    u = np.ones((len(x), 9))
    w = fit_policy(x, u)
    assert select(SUPPORT, "stopped", x[0] @ w) == 8
    assert select("agent_trace_observability", "stopped", x[0] @ w) == 0
    np.testing.assert_allclose(fit_policy(x, u + x[:, 1, None]), w, atol=1e-12)
    with pytest.raises(ValueError):
        fit_policy(x, u[:, :8])


def test_locale_features_ignore_labels_and_reject_missing_supervision_as_input():
    row, _ = example()

    def identity(v):
        return v

    ranker = type("Identity", (), {"filter": staticmethod(identity)})()
    speaker = Speaker(np.zeros(BINS + 1))
    w = np.zeros((SIZE + 1, len(GROUPS) + 5), dtype=np.float32)
    w[0, -5] = 8
    model = Language(w, Dialogue.fit(speaker, [row]))
    _, a = model(row, ranker)
    _, b = model(dict(row, questions=[], id="other"), ranker)
    assert a == b and a[1] > a[2]
    assert tokens("Mañana 925") == tokens("MAÑANA")
    assert tokens("") == [0]
    assert len(a) == 64


def test_calibration_normalizes_joint_distribution_and_retains_field_marginals():
    pytest.importorskip("torch")
    rng = np.random.default_rng(92)

    def data(n):
        return (
            rng.random(n),
            rng.random((n, 5)),
            np.eye(4)[np.arange(n) % 4],
            rng.random((n, 5)) < 0.7,
        )

    source, cal, test = data(120), data(64), data(24)
    model = WorkflowRisk.fit(source, cal)
    probs = model.distribution(*test[:3])
    fields, p = model.predict(*test[:3])
    np.testing.assert_allclose(probs.sum(1), 1)
    np.testing.assert_allclose(probs[:, 0], p)
    assert np.all(fields >= p[:, None]) and np.all(fields <= 1)
    clone = WorkflowRisk(model.field.copy(), model.joint.copy(), model.correction.copy())
    np.testing.assert_allclose(clone.distribution(*test[:3]), probs)


def test_multilingual_embedding_optimizes_both_heads():
    pytest.importorskip("torch")
    from akasha_model.locale_support import fit_encoder

    left = np.eye(len(GROUPS))[:2]
    texts = ["cuenta contraseña", "paquete entrega"] * 5
    w = fit_encoder(texts, list(left) * 5, texts, [0, 2] * 5)
    assert np.isfinite(w).all()
    for text, i, j in zip(texts[:2], (0, 1), (0, 2), strict=True):
        s = w[tokens(text)].sum(0)
        assert s[:-5].argmax() == i and s[-5:].argmax() == j
