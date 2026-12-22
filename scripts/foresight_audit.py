"""Check reliability drift and distinguish the four possible temporal states."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, components, decoders, partitions
from delta_fit import contexts, heads
from event_data import UNSEEN, check_splits
from foresight_data import ROOT
from foresight_official import Foresight
from history_fit import memory
from stream_official import score
from suffix_fit import restore
from utility_stress import FRESH

from akasha_model.history_fusion import trigrams
from akasha_model.stream_risk import Hierarchy


def states(seed, mem, candidates):
    # The connectors and status phrases here are excluded from training.
    for arm in ("state", "retain", "safe", "slim"):
        model = candidates[arm]

        def encode(words, net=model.encoder):
            return net(torch.tensor([trigrams(t, 64) for t in words], device="cuda"))

        emb = encode([s for group in FRESH for s in group])
        a = mem.associate(emb)[0]
        b = a[torch.arange(len(a), device="cuda") ^ 1]
        links = encode(UNSEEN)
        cases = {
            "absent": (a, 0, False, 1),
            "revoked": (a, 3, True, 2),
            "update": (b, 0, True, 0),
            "previous": (b, 4, True, 0),
            "agree": (a, 1, True, 0),
            "conflict": (b, 1, True, 3),
        }
        for name, (other, i, present, target) in cases.items():
            mask = torch.full((len(a),), present, device="cuda")
            link = links[i].expand_as(emb) if present else torch.zeros_like(emb)
            _, status = model.head.resolve(mem, a, other, link, mask)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=arm,
                        probe=name,
                        total=len(a),
                        hits=int((status.argmax(1) == target).sum()),
                        confirmed=int((status[:, 0] >= 0.95).sum()),
                    )
                ),
                flush=True,
            )


def reliability(
    seed,
    split,
    parts,
    ds,
    readers,
    mem,
    students,
    data,
    policy,
    *,
    arms=("scale", "safe", "compact", "slim"),
):
    rows = parts[split]
    domain = np.array([[int(t == row["workflow"]) for t in ds] for row in rows])
    hits = {}
    for arm in arms:
        record = np.zeros((len(rows), 8))
        for t, (ix, v, ids, prior) in data.items():
            logits, success = score(arm, t, readers[t], mem, students, v, ids, prior)
            prob = logits.softmax(1)
            mass, pred = prob.max(1)
            options = ds[t].options
            chosen = options[pred]
            y = torch.tensor(
                [[q["label"] for q in rows[j]["questions"]] for j in ix], device="cuda"
            )
            marg = (prob[:, :, None] * (options[None] == chosen[:, None])).sum(1)
            record[ix] = (
                torch.cat(
                    [
                        mass[:, None],
                        marg,
                        (chosen == y).all(1)[:, None],
                        (mass if success is None else success.sigmoid())[:, None],
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
        h = policy["calibration"][arm]
        cal = Hierarchy(np.array(h["field"]), np.array(h["joint"]))
        mass = record[:, [0, 7]] if success is not None else record[:, 0]
        _, c = cal.predict(mass, record[:, 1:6], domain)
        y = record[:, 6]
        hits[arm] = y
        for kind, p in (("raw", record[:, 7]), ("calibrated", c)):
            accept = p >= 0.95
            ranked = np.argsort(-p, kind="stable")[: len(rows) // 10]
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=arm,
                        split=split,
                        kind=kind,
                        n=len(rows),
                        hits=int(y.sum()),
                        estimate=float(p.mean()),
                        accepted=int(accept.sum()),
                        wrong=int((1 - y[accept]).sum()),
                        top10=int(y[ranked].sum()),
                        brier=float(np.mean((p - y) ** 2)),
                    )
                ),
                flush=True,
            )
    return hits


@torch.no_grad()
def main(folder):
    check_splits()
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        readers = heads(seed, ds)
        mem = memory(seed, ds)
        students = Foresight().students(seed, ds)
        policy = json.loads((ROOT / f"policy-{seed}.json").read_text(encoding="utf8"))
        assert policy["tasks"] == list(ds)
        states(seed, mem, students["candidates"])
        suffix = restore(seed, ds)
        for k in ("train", "cal", "risk", "test"):
            data = contexts(seed, k, parts, ds, suffix, old["weight"])
            reliability(seed, k, parts, ds, readers, mem, students, data, policy)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
