"""Measure confidence drift, incremental wins and the use of multi-path forecasts."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, decoders, partitions
from branch_official import ROOT, Branch
from history_fit import DEST
from latent_fit import load
from refeed_audit import main as audit
from stream_official import GRID

from akasha_model.refeed import folds
from akasha_model.risk_bound import certificate
from akasha_model.stream_risk import Hierarchy, _fit


def check_fit(rows, seed, arm):
    state = arm.state
    held = load(ROOT / f"held-{state['origin']}-{seed}.pt")
    split = held["fold"].cpu().numpy()
    np.testing.assert_array_equal(split, folds(rows, seed))
    assert np.bincount(split).tolist() == [200] * 5
    x = held["features"].cpu().double().numpy()
    y = held["correct"].cpu().numpy()
    assert len(x) == len(y) == len(rows)
    np.testing.assert_array_equal(
        x[:, 6:], [[int(t == row["workflow"]) for t in state["tasks"]] for row in rows]
    )
    np.testing.assert_allclose(_fit(x, y), state["risk"].cpu().numpy(), rtol=1e-6)


def without_score(model, ds, parts, seed, tag):
    """Refit the hierarchy without the extra logit, keeping native predictions fixed."""
    sets = []
    for split in ("cal", "risk", "test"):
        rows = parts[split]
        ids = load(DEST / f"{split}.pt")[1]
        record = torch.empty(len(rows), 11, device="cuda")
        domain = np.array([[int(r["workflow"] == t) for t in ds] for r in rows])
        for t, d in ds.items():
            ix = [i for i, r in enumerate(rows) if r["workflow"] == t]
            scores, _ = model(t, d, ids[ix], None)
            p = scores.softmax(1)
            mass, pred = p.max(1)
            chosen = d.options[pred]
            y = torch.tensor(
                [[q["label"] for q in rows[i]["questions"]] for i in ix], device="cuda"
            )
            marg = (p[:, :, None] * (d.options[None] == chosen[:, None])).sum(1)
            record[ix] = torch.cat((mass[:, None], marg, (chosen == y).float()), 1)
        z = record.cpu().numpy()
        sets.append((z[:, 0], z[:, 1:6], domain, z[:, 6:].astype(bool)))
    cal, risk, test = sets
    h = Hierarchy.fit(*cal)
    cutoff = certificate(h.predict(*risk[:3])[1], ~risk[3].all(1), GRID)[0]
    p = h.predict(*test[:3])[1]
    print(
        json.dumps(
            dict(
                seed=seed,
                without=tag,
                brier=float(np.mean((p - test[3].all(1)) ** 2)),
                cutoff=cutoff,
            )
        )
    )


@torch.no_grad()
def main(folder):
    experiment = Branch()
    audit(
        folder,
        experiment,
        experiment.base[1:],
        (("fix", "v0"), ("fix", "plain"), ("both", "fix"), ("cfix", "v0"), ("cboth", "cfix")),
    )
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        students = experiment.students(seed, ds)
        for tag in ("direct", "light"):
            check_fit(parts["train"], seed, students["candidates"][tag])
            without_score(students["candidates"][tag], ds, parts, seed, tag)
        for tag in ("fork", "cfork"):
            arm = students["candidates"][tag]
            fn = arm.predict
            ids = load(DEST / "test.pt")[1]
            use = fn.switches(arm.base.encoder(ids))
            print(json.dumps(dict(seed=seed, arm=tag, switches=int(use.sum()), n=len(use))))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
