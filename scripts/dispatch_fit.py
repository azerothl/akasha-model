"""Estimate branch contrasts on held-out proxies and train depth on the frozen parents."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, components, decoders, partitions
from align_cases import generate
from align_fit import ROOT as SOURCE
from align_fit import Candidate
from delta_fit import contexts, heads
from repair_fit import held_data
from suffix_fit import restore

from akasha_model.dispatch import choices, facts, fit_gain
from akasha_model.ledger import FOCUS, learn
from akasha_model.refeed import folds

ROOT = Path("runs/dispatch")
COST = {"large": 0.012, "small": 0.003, "head": 0.0}
PARENTS = ("small_mix", "large_mix")
NEW = ("head_small", "head_large", "adaptive_small", "adaptive_large", "routed", "dynamic")


class Depth:
    def __init__(self, parent, h):
        self.parent = parent
        self.needs_prior = parent.needs_prior
        self.h = h

    def __call__(self, name, read, ids, prior):
        p = self.parent
        return p.model.decide(
            p.index[name],
            ids,
            read.options,
            prior if self.needs_prior else p.bias[name],
            read,
            horizon=self.h,
        ), None


def utility(logits, options, y):
    correct = options[logits.argmax(1)] == y
    return 0.6 * correct.all(1) + 0.4 * correct.float().mean(1)


def pack(logits, options):
    p = logits.softmax(1)
    mass, pred = p.max(1)
    choice = options[pred]
    marg = (p[:, :, None] * (options[None] == choice[:, None])).sum(1)
    return torch.cat((choice.float(), mass[:, None], marg), 1)


def train_router(task, subset, split, options, extra, x, small, large, y):
    keys = choices(task)
    scores = {"small": small, "large": large}
    if task in FOCUS:
        feats = torch.tensor(x, dtype=torch.float32, device="cuda")
        head = torch.empty_like(small)
        for f in range(5):
            keep = [r for r, g in zip(subset, split, strict=True) if g != f]
            w = learn(keep, options.cpu().numpy(), extra).cuda()
            test = torch.as_tensor(split == f, device="cuda")
            head[test] = feats[test] @ w
        scores = {k: 0.65 * v + 0.75 * head for k, v in scores.items()}
        scores["head"] = head
    gain = torch.stack([utility(scores[k], options, y) for k in keys], 1).cpu().numpy()
    costs = [COST[k] for k in keys]
    # Exclude each case from the meta fit used to produce calibration covariates.
    winner = np.empty(len(x), dtype=np.int64)
    for f in range(5):
        keep = split != f
        winner[~keep] = (x[~keep] @ fit_gain(x[keep], gain[keep], costs)).argmax(1)
    pred = torch.stack([scores[k] for k in keys], 1)[torch.arange(len(x)), torch.tensor(winner)]
    scores["routed"] = pred
    return fit_gain(x, gain, costs), {k: pack(v, options) for k, v in scores.items()}


@torch.no_grad()
def main(folder):
    parts = partitions(folder)
    rows = parts["train"]
    ds = decoders(rows)
    extra = list(generate(rows, "train", 1200))
    readouts = torch.load(SOURCE / "readouts.pt", map_location="cuda", weights_only=True)["mix"]
    ROOT.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        inputs = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        readers = heads(seed, ds)
        parents = {base: Candidate(seed, base + "_map", ds) for base in ("small", "large")}
        held = held_data(seed, rows)
        split = folds(rows, seed)
        params = {}
        heldout = {k: torch.empty(len(rows), 11) for k in NEW}
        for task, d in ds.items():
            idx, large, small = held[task]
            ids, _, grams, prior = inputs[task]
            assert idx.tolist() == ids
            subset = [rows[i] for i in ids]
            x = np.asarray([facts(r) for r in subset], dtype=float)
            y = torch.tensor([[q["label"] for q in r["questions"]] for r in subset], device="cuda")
            route, raw = train_router(
                task,
                subset,
                split[ids],
                d.options,
                [r for r in extra if r["workflow"] == task],
                x,
                small,
                large,
                y,
            )
            weights = {"route": route.tolist()}
            for name in NEW:
                key = "routed" if name in ("dynamic", "routed") else name.split("_")[-1]
                if name.startswith("head_") and task in FOCUS:
                    key = "head"
                heldout[name][ids] = raw[key].cpu()
            for base, parent in parents.items():
                utility_by_depth = []
                for h in range(4):
                    s = Depth(parent, h)(task, readers[task]["plain"], grams, prior)[0]
                    if task in FOCUS:
                        s = 0.65 * s + 0.75 * (
                            torch.tensor(x, device="cuda", dtype=s.dtype) @ readouts[task]
                        )
                    utility_by_depth.append(utility(s, d.options, y))
                gains = torch.stack(utility_by_depth, 1).cpu().numpy()
                weights[base] = fit_gain(x, gains, [0, 0.0005, 0.001, 0.0015]).tolist()
            params[task] = weights
            print(
                json.dumps(
                    dict(seed=seed, task=task, route=np.bincount((x @ route).argmax(1)).tolist())
                ),
                flush=True,
            )
        torch.save(heldout, ROOT / f"held-{seed}.pt")
        (ROOT / f"dispatch-{seed}.json").write_text(json.dumps(params), encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
