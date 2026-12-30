"""Fit matched checkpoints without using test dossiers."""

import argparse
from pathlib import Path

import torch

from akasha_model.hybrid import Hybrid, save_hybrid, tiny
from akasha_model.hybrid_bench import SPLITS, batch, fit_temperature, predict, train
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.hybrid_codes import pretrain
from akasha_model.hybrid_loss import Weights

SEEDS = (17, 29, 41)
ARMS = ("v0", "continuous", "joint", "linked")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("runs/continuous"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    cases = [dossier(i) for i in SPLITS["train"]]
    batches = [batch(cases[i : i + 16], args.device) for i in range(0, len(cases), 16)]
    cal = batch([dossier(i) for i in SPLITS["cal"]], args.device)
    for seed in SEEDS:
        for name in ARMS:
            torch.manual_seed(seed)
            m = tiny().to(args.device)
            if name in ("linked", "continuous"):
                m = Hybrid(m, "v1" if name == "linked" else name).to(args.device)
            if name == "continuous":
                pretrain(m.generator.tokenizer, batches)
            train(m, batches.copy(), seed, 160, Weights(coherence=0 if name == "v0" else 0.1))
            m.eval()
            with torch.no_grad():
                m.set_temperature(fit_temperature(predict(m, cal), cal))
            path = args.folder / f"{name}-{seed}.pt"
            if isinstance(m, Hybrid):
                save_hybrid(m, path)
            else:
                torch.save(m.state_dict(), path)
            print(name, seed, flush=True)


if __name__ == "__main__":
    main()
