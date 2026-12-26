"""Regenerate V0 and frozen source predictions on CUDA, with disjoint calibration sets."""

import sys
from pathlib import Path

import torch
from ground_fit import OUT as PREVIOUS
from ground_fit import SEEDS, Weights, attach, base, cache, chunks, load, read, train, upgrade

OUT = Path("runs/coherent")


@torch.no_grad()
def source_predictions(m, batches):
    ps = []
    for b in batches:
        inputs = {k: v for k, v in b.items() if k not in ("label", "target", "valid", "valid_mask")}
        logits = m.filter(inputs)[0]
        ps.append(torch.nn.functional.pad(logits.softmax(-1), (0, 5 - logits.shape[-1])))
    return torch.cat(ps).reshape(-1, 5, 5).cpu()


def train_v0(batches, seed):
    torch.manual_seed(seed)
    m = base().cuda()
    train(m, batches.copy(), seed, 3 * len(batches), Weights(coherence=0))
    return m


def source_model(seed):
    m = upgrade(load(seed, True, "no_teacher"), True, menu=False)
    m.load_state_dict(
        torch.load(PREVIOUS / f"source-{seed}.pt", weights_only=True, map_location="cuda")
    )
    return m.eval()


def main(folder):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cal, risk, test = read(folder)
    baseline = chunks(rows, 4, 2)
    temp = chunks(cal, 8, 1)
    risk_batches = chunks(risk, 8, 1)
    test_batches = chunks(test, 8, 1)
    held = risk_batches + test_batches
    sourced = (
        attach([dict(b) for b in temp], cal, 8, 1)
        + attach([dict(b) for b in risk_batches], risk, 8, 1)
        + attach([dict(b) for b in test_batches], test, 8, 1)
    )
    for seed in SEEDS:
        m = train_v0(baseline, seed)
        v0 = cache(m, temp, held)
        torch.save(v0, OUT / f"v0-{seed}.pt")
        m = source_model(seed)
        p = source_predictions(m.eval(), sourced)
        torch.save(p, OUT / f"source-{seed}.pt")
        print(seed, p.shape, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
