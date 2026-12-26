"""Check unseen label combinations and suffix forecasts without demonstrations."""

import json

import torch
from episode_audit import restore
from episode_data import OUT, SEEDS, UNKNOWN, load
from transition_fit import DEST, factor_inputs, restore_step
from transition_transfer import group


@torch.inference_mode()
def main():
    meta = load(OUT / "meta.pt")
    labels = meta["train"]["labels"]
    combinations = labels.unique(dim=0)
    majority = labels.mode(dim=0).values
    for seed in SEEDS:
        states = load(OUT / f"states-{seed}.pt")
        head = restore(seed, -1)
        options = head[2].options
        for keys in (["test"], UNKNOWN):
            ids, y, state = group(meta, states, keys)
            novel = ~(y[:, None] == combinations).all(-1).any(1)
            x, prior, *_ = factor_inputs(head, state, ids)
            results = {}
            for mix in (False, True):
                net = restore_step(DEST / f"step-{seed}-{mix}.pt")
                scores, future, _ = net(x, prior, options)
                hit = options[scores.argmax(1)] == y
                forecast = future[:, 0, 1:].argmax(-1) == y[:, 1:]
                results[str(mix)] = [
                    int(hit[novel].all(1).sum()),
                    int(hit[novel].sum()),
                    int(forecast.sum()),
                    int(forecast.all(1).sum()),
                ]
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        n=int(novel.sum()),
                        majority=int((majority[1:] == y[:, 1:]).sum()),
                        factor=int((options[prior.argmax(1)] == y)[novel].all(1).sum()),
                        v0=int((state["v0"].argmax(-1) == y)[novel].all(1).sum()),
                        results=results,
                    )
                )
            )


if __name__ == "__main__":
    main()
