"""Check risk transfer on raw held-out scores and frozen validation calibration."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from delta_fit import contexts, heads
from foresight_audit import reliability
from history_fit import DEST, memory
from history_official import batches
from latent_fit import load
from refeed_official import ROOT, Refeed
from stream_official import model_fn, paired_intervals
from suffix_fit import restore


def compare_v0(v, ds, rows, split, seed):
    calls = {t: model_fn("v0", d, None, None, v, None, None, None, None) for t, d in ds.items()}
    y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows], device="cuda")
    data = batches(rows, load(DEST / f"{split}.pt"))
    chosen = torch.cat([calls[t](b)[:, :5] for t, b in data])
    correct = (chosen == y).all(1)
    print(json.dumps(dict(seed=seed, control=split, hits=int(correct.sum()), n=len(rows))))
    return correct.float().cpu().numpy()


@torch.no_grad()
def main(folder):
    parts = partitions(folder)
    ds = decoders(parts["train"])
    records = {k: [] for k in ("v0", "greedy", "plain", "scale")}
    for seed in SEEDS:
        v, _, _, old, _ = components(seed)
        readers = heads(seed, ds)
        mem = memory(seed, ds)
        students = Refeed().students(seed, ds)
        policy = json.loads((ROOT / f"policy-{seed}.json").read_text(encoding="utf8"))
        assert policy["tasks"] == list(ds)
        suffix = restore(seed, ds)
        for k in ("train", "cal", "risk", "test"):
            data = contexts(seed, k, parts, ds, suffix, old["weight"])
            hits = reliability(
                seed,
                k,
                parts,
                ds,
                readers,
                mem,
                students,
                data,
                policy,
                arms=(
                    "greedy",
                    "plain",
                    "scale",
                    "compact",
                    "safe",
                    "slim",
                    "select",
                    "guard",
                    "protected",
                ),
            )
            if k == "test":
                hits["v0"] = compare_v0(v, ds, parts[k], k, seed)
                for name in records:
                    records[name].append(hits[name])
        for k in ("noise", "shift"):
            compare_v0(v, ds, parts[k], k, seed)
    paired_intervals(
        records, (("greedy", "v0"), ("greedy", "scale"), ("greedy", "plain")), ds, parts["test"]
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
