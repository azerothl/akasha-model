"""Cross-fit linked heads, two residual weights and a low-cost early router."""

import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, decoders, partitions
from bridge_fit import load_folds
from dispatch_fit import pack, utility
from repair_fit import held_data

from akasha_model.blend import TRACE, fit, observations, pool
from akasha_model.dispatch import fit_gain
from akasha_model.ledger import FOCUS, WIDTH, learn
from akasha_model.stride import MODES, inputs, joint_fit, scale

ROOT = Path("runs/stride")


def training(task, rows):
    x = torch.tensor([inputs(task, r["context"]) for r in rows], dtype=torch.float32)
    y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows])
    soft = torch.zeros(len(x), 5, 5)
    for i, r in enumerate(rows):
        for j, q in enumerate(r["questions"]):
            soft[i, j, : len(q["target"])] = torch.tensor(q["target"])
    assert torch.isfinite(x).all()
    return x, y, soft


def crossfit(task, subset, opts, split, prior, old):
    x, y, soft = training(task, subset)
    focus = task in FOCUS
    linked = torch.empty_like(prior[:, 0])
    evidence = torch.empty_like(linked)
    for f in range(5):
        keep = split != f
        linked[~keep] = x[~keep] @ joint_fit(x[keep], opts, y[keep], soft[keep])
        if not focus:
            w = learn(
                [r for r, g in zip(subset, keep, strict=True) if g],
                opts.numpy(),
                design=observations,
            )
            evidence[~keep] = x[~keep, :WIDTH] @ w
    state = {"matrix": joint_fit(x, opts, y, soft)}
    if focus:
        return state, {k: pack(linked, opts) for k in MODES}
    small = old.cpu()
    zero, three = prior[:, 4], prior[:, 7]
    single = three if task == TRACE else small
    # Match the historical adaptive head. Keep each held row out of its scale and gate fit.
    residual = torch.empty_like(linked)
    z = (x[:, :WIDTH], evidence, small, zero, three)
    for f in range(5):
        keep = split != f
        w = fit(*(v[keep] for v in z), opts, y[keep])
        residual[~keep] = pool("adaptive", *(v[~keep] for v in z), w)
    models = [linked]
    for name, expert in (("targeted", single), ("mixture", residual)):
        state[name] = scale(linked, expert, opts, y)
        result = torch.empty_like(linked)
        for f in range(5):
            keep = split != f
            alpha = scale(linked[keep], expert[keep], opts, y[keep])
            result[~keep] = linked[~keep] + alpha * expert[~keep]
        models.append(result)
    gains = torch.stack([utility(s, opts, y) for s in models], 1).numpy()

    def router(keep):
        return fit_gain(x.numpy()[keep], gains[keep], [0.0, 0.005, 0.012], penalty=55.0)

    state["router"] = torch.from_numpy(router(split != -1))
    models = torch.stack(models, 1)
    all_scores = {k: pack(s, opts) for k, s in zip(MODES[:3], models.unbind(1), strict=True)}
    chosen = np.empty(len(y), dtype=np.int64)
    for f in range(5):
        keep = split != f
        chosen[~keep] = (x.numpy()[~keep] @ router(keep)).argmax(1)
    all_scores["early"] = pack(models[torch.arange(len(x)), chosen], opts)
    return state, all_scores


@torch.no_grad()
def main(folder):
    ROOT.mkdir(exist_ok=True, parents=True)
    rows = partitions(folder)["train"]
    ds = decoders(rows)
    for seed in SEEDS:
        old = held_data(seed, rows)
        weights = {}
        held = {k: torch.empty(len(rows), 11) for k in MODES}
        for t, ix, s, split in load_folds(seed, rows):
            idx, _, small = old[t]
            assert idx.tolist() == ix
            state, scores = crossfit(t, [rows[i] for i in ix], ds[t].options.cpu(), split, s, small)
            weights[t] = state
            for k, raw in scores.items():
                assert torch.isfinite(raw).all()
                held[k][ix] = raw
            print(seed, t, state.get("targeted"), state.get("mixture"), flush=True)
        assert set(weights) == set(ds)
        torch.save(dict(weights=weights, held=held, tasks=list(ds)), ROOT / f"fit-{seed}.pt")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
