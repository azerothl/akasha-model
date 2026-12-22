"""Check dossier generalization with frozen models and independent metadata edits."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from history_fit import ARMS, DEST, features, memory, prepare
from latent_fit import OUT, load
from suffix_fit import restore

from akasha_model.history_fusion import Fusion, NativeStudent


@torch.inference_mode()
def main(folder):
    parts = partitions(folder)
    ds = decoders(parts["train"])
    splits = ("noise", "shift")
    prepare(parts, splits)
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        suffix = restore(seed, ds)
        mem = memory(seed, ds)
        native = NativeStudent().cuda().eval()
        native.load_state_dict(load(DEST / f"student-{seed}.pt"))
        for k in splits:
            data = load(OUT / f"{k}-{seed}.pt")
            vec, ids = load(DEST / f"{k}.pt")
            rows = parts[k]
            counts = dict.fromkeys(("suffix", *ARMS), 0)
            for task, d in ds.items():
                ix = [i for i, r in enumerate(rows) if r["workflow"] == task]
                y = torch.tensor(
                    [[q["label"] for q in rows[i]["questions"]] for i in ix], device="cuda"
                )
                p, z, c = [data[n][ix] for n in ("p", "z", "c")]
                prior = suffix[task](p, z, c, d.scores(p) + old["weight"] * d.bias)
                scores = {"suffix": prior}
                for arm in ARMS:
                    x = features(arm, mem, native, vec[ix], ids[ix])
                    head = Fusion(d.options, x.shape[-1]).cuda().eval()
                    head.load_state_dict(load(DEST / f"{arm}-{task}-{seed}.pt"))
                    scores[arm] = head(x, prior)
                for arm, pred in scores.items():
                    counts[arm] += int((d.options[pred.argmax(1)] == y).all(1).sum())
            print(json.dumps(dict(seed=seed, split=k, n=len(rows), hits=counts)), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
