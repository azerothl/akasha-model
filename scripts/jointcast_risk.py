"""Larger holdouts from a strict refit. Never reuse full-data supervision."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, partitions
from foresight_roll import domains
from history_fit import DEST
from jointcast_official import ARMS, ROOT, build
from latent_fit import load
from relay_official import checked, inputs, labels
from repair_folds import shadow
from repair_official import held_sets
from stream_official import GRID, calibration_inputs

from akasha_model.history_fusion import trigrams
from akasha_model.jointcast_risk import TailError, top_field
from akasha_model.refeed import folds
from akasha_model.relay_policy import Partial, partial_certificate
from akasha_model.risk_bound import certificate
from akasha_model.stream_risk import Hierarchy


@torch.no_grad()
def predict(net, ds, bank, codes, rows, ids):
    y, domain = labels(rows, ds)
    raw = torch.empty(len(rows), 11, device="cuda")
    for t, (name, d) in enumerate(ds.items()):
        ix = [i for i, r in enumerate(rows) if r["workflow"] == name]
        scores, _ = net(t, ids[ix], d.options, 0.5 * d.bias, bank, codes)
        p = scores.softmax(1)
        mass, best = p.max(1)
        choice = d.options[best]
        marg = (p[:, :, None] * (d.options[None] == choice[:, None])).sum(1)
        raw[ix] = torch.cat((choice.float(), mass[:, None], marg), 1)
    out = raw.cpu().numpy()
    return out[:, 5], out[:, 6:], domain, out[:, :5] == y


def join(a, b):
    return tuple(np.concatenate((x, y)) for x, y in zip(a, b, strict=True))


def audit(seed, model, cal, risk, test):
    h = Hierarchy.fit(*cal)
    _, r = h.predict(*risk[:3])
    _, p = h.predict(*test[:3])
    threshold, bounds = certificate(r, ~risk[3].all(1), GRID)
    record = dict(seed=seed, model=model, cal=len(cal[0]), risk=len(risk[0]))
    print(
        json.dumps(
            dict(
                **record,
                joint=threshold,
                bounds=bounds,
                accepted=int((p >= threshold).sum()),
                hits=int(test[3].all(1).sum()),
                brier=float(np.mean((p - test[3].all(1)) ** 2)),
            )
        ),
        flush=True,
    )
    for name, est in (("partial", Partial), ("tail", TailError)):
        fitted = est.fit(*cal)
        r = fitted.predict(*risk[:3])
        p = fitted.predict(*test[:3])
        for mode, keep in (("all", lambda x: x), ("one", top_field)):
            cutoff, bounds = partial_certificate(keep(r), risk[3])
            use = keep(p) >= cutoff
            high = keep(p) >= 0.95
            print(
                json.dumps(
                    dict(
                        **record,
                        method=name,
                        mode=mode,
                        cutoff=cutoff,
                        bounds=bounds,
                        brier=float(np.mean((p - test[3]) ** 2)),
                        selected=int(use.sum()),
                        errors=int((use & ~test[3]).sum()),
                        high=int(high.sum()),
                        miss=int((high & ~test[3]).sum()),
                    )
                ),
                flush=True,
            )


def evaluate_proxy(seed, tag, net, ds, bank, codes, parts, ids, split, train):
    rows = parts["train"]

    def read(part):
        if isinstance(part, int):
            ix = np.flatnonzero(split == part)
            assert not np.intersect1d(ix, train).size
            return predict(net, ds, bank, codes, [rows[i] for i in ix], ids[ix])
        return predict(net, ds, bank, codes, parts[part], load(DEST / f"{part}.pt")[1])

    cal, risk, test = map(read, ("cal", "risk", "test"))
    a, b = read(3), read(4)
    audit(seed, tag, cal, risk, test)
    audit(seed, tag, cal, join(join(risk, a), b), test)
    audit(seed, tag, join(cal, a), join(risk, b), test)


@torch.no_grad()
def official(folder):
    """Compare frozen joint confidence to the validation base rate for each arm."""
    parts, ds, items = inputs(folder)
    for seed in SEEDS:
        state = json.loads((ROOT / f"policy-{seed}.json").read_text(encoding="utf8"))
        assert state["tasks"] == list(ds)
        svc = build(seed, ds, items["test"])
        held = held_sets(seed, parts["train"], ds)
        sets = {k: [] for k in ARMS}
        for split in ("cal", "risk", "test"):
            predictions, _, _ = checked(svc, items[split])
            y, domain = labels(parts[split], ds)
            for k, out in predictions.items():
                sets[k].append((*calibration_inputs(out), domain, out[:, :5] == y))
        for k, (cal, risk, test) in sets.items():
            w = state["models"][k]
            frozen = Hierarchy(np.array(w["field"]), np.array(w["joint"]))
            _, confidence = frozen.predict(*test[:3])
            rate = cal[3].all(1).mean()
            success = test[3].all(1)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=k,
                        rate=float(rate),
                        hits=int(success.sum()),
                        brier=float(np.mean((confidence - success) ** 2)),
                        constant=float(np.mean((rate - success) ** 2)),
                        bias=float(np.mean(confidence - success)),
                    )
                ),
                flush=True,
            )
            audit(seed, k, cal, risk, test)
            if k not in ("v0", "plain"):
                proxy = held["scale" if k == "fix" else "compact"]
                audit(seed, k, join(proxy, cal), risk, test)
        del svc


def main(folder):
    parts = partitions(folder)
    rows = parts["train"]
    vec, ids = load(DEST / "train.pt")
    data = list(domains())
    bank = torch.cat([z for _, _, _, z, _ in data])
    keys = torch.tensor([trigrams(t, 64) for *_, targets in data for t in targets], device="cuda")
    windows = [(grams, x, y[:, 0], z) for grams, x, y, z, _ in data]
    assert sum(len(x) for _, x, _, _ in windows) == 343940
    for seed in SEEDS:
        split = folds(rows, seed)
        train = np.flatnonzero(split < 3)
        assert np.bincount(split).tolist() == [200] * 5
        large, small, ds, codes = shadow(rows, train, seed, windows, bank, keys, vec, ids)
        for tag, net in (("native", large), ("compact", small)):
            evaluate_proxy(seed, tag, net, ds, bank, codes, parts, ids, split, train)


if __name__ == "__main__":
    if "--official" in sys.argv:
        official(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]))
