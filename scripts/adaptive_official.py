"""Fit a paired utility router on validation, evaluate on fresh GPU predictions."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from coherent_fit import attach, base, chunks, source_model
from latent_fit import PREVIOUS, load
from latent_prepare import OUT as LATENT
from latent_prepare import SEEDS, inputs, partitions

from akasha_model.adaptive_joint import (
    finite_cutoff,
    fit_selector,
    monotone_success,
    proposals,
    select,
)
from akasha_model.coherent import JointDecoder, error_risk, signature
from akasha_model.hybrid_bench import paired, predict
from akasha_model.latent_joint import Interactions, evidence
from akasha_model.selective import confidence

OUT = Path("runs/adaptive")


def components(seed):
    v = base().cuda().eval()
    v.load_state_dict(load(LATENT / f"v0-{seed}.pt"))
    source = source_model(seed)
    cfg = load(LATENT / f"latent-{seed}.pt")
    old = load(PREVIOUS / f"decoder-{seed}.pt")
    nets = {}
    for task, weights in cfg["models"].items():
        net = Interactions().cuda().eval()
        net.load_state_dict(weights)
        nets[task] = net
    return v, source, cfg, old, nets


def decoders(train):
    return {
        k: JointDecoder([r for r in train if r["workflow"] == k], "cuda")
        for k in sorted({r["workflow"] for r in train})
    }


@torch.inference_mode()
def run(seed, parts, batches, ds):
    v, m, cfg, old, nets = components(seed)
    outputs = {}
    for k, bs in batches.items():
        labels = torch.tensor(
            [[q["label"] for q in r["questions"]] for r in parts[k]], device="cuda"
        )
        p, z, c = [torch.cat(items) for items in zip(*(evidence(m, b) for b in bs), strict=True)]
        v0 = torch.cat(
            [
                torch.nn.functional.pad(
                    predict(v, b).softmax(-1), (0, 5 - b["marker_mask"].size(1))
                )
                for b in bs
            ]
        ).reshape(-1, 5, 5)
        proposals_by_task = []
        indices = []
        for task, d in ds.items():
            idx = torch.tensor(
                [i for i, r in enumerate(parts[k]) if r["workflow"] == task], device="cuda"
            )
            indices.append(idx)
            proposals_by_task.append(
                proposals(d, p[idx], z[idx], c[idx], nets[task], cfg["weight"], cfg["scale"])
            )
        order = torch.cat(indices).argsort()
        prop = tuple(torch.cat(items)[order] for items in zip(*proposals_by_task, strict=True))
        if k == "cal":
            router = fit_selector(prop[2], prop[0], labels)
        chosen, mass, use = select(prop, router)
        if k == "risk":
            # Use disjoint halves to fit logistic parameters and a retention threshold.
            params = monotone_success(mass[::2], (chosen[::2] == labels[::2]).all(1))
        if k == "cal":
            continue
        arms = dict(
            v0=(v0.argmax(-1), 1 - confidence(v0)),
            joint=(prop[0][:, 0], error_risk(prop[1][:, 0], old["params"])),
            latent=(prop[0][:, 1], error_risk(prop[1][:, 1], cfg["params"])),
            router=(chosen, error_risk(mass, params)),
        )
        if k == "risk":
            cuts = {a: finite_cutoff(t[1::2], 0.80) for a, (_, t) in arms.items()}
            torch.save(dict(router=router, params=params, cuts=cuts), OUT / f"route-{seed}.pt")
            continue
        for arm, (pred, risk) in arms.items():
            hits = pred == labels
            exact = hits.all(1)
            keep = risk <= cuts[arm]
            outputs[k, arm] = exact.float().cpu().numpy()
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=arm,
                        suite=k,
                        exact=float(exact.float().mean()),
                        field=float(hits.float().mean()),
                        brier=float(((risk - (~exact).float()) ** 2).mean()),
                        kept=int(keep.sum()),
                        correct=int((keep & exact).sum()),
                        confident=int((risk < 0.5).sum()),
                        latent=int(use.sum()),
                        changed=int((prop[0][:, 0] != chosen).any(1).sum()),
                    )
                ),
                flush=True,
            )
    return outputs


def main(folder):
    OUT.mkdir(exist_ok=True, parents=True)
    parts = partitions(folder)
    ds = decoders(parts["train"])
    batches = {}
    for k in ("cal", "risk", "test", "shift", "noise"):
        rows = parts[k]
        if any(signature(r) != ds[r["workflow"]].schema for r in rows):
            raise ValueError("unknown schema")
        batches[k] = [inputs(b) for b in attach(chunks(rows, 8, 1), rows, 8, 1)]
    runs = [run(seed, parts, batches, ds) for seed in SEEDS]
    for arm in ("v0", "joint", "latent"):
        print(
            json.dumps(
                dict(
                    base=arm,
                    delta=paired(np.mean([r["test", "router"] - r["test", arm] for r in runs], 0)),
                )
            )
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
