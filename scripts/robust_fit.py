"""Paired nuisance training for the robust continuous candidate."""

import argparse
import random
import string
from pathlib import Path

import torch
from continuous_fit import SEEDS

from akasha_model.hybrid import Hybrid, save_hybrid, tiny
from akasha_model.hybrid_bench import SPLITS, batch, fit_temperature, predict, train
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.hybrid_codes import pretrain
from akasha_model.hybrid_loss import Weights
from akasha_model.robust import features


def make(cases, variant=None, wide=False, bind=False):
    alt = []
    for c in cases:
        core = c.state.split(" id=")[0]
        n = (c.key * 91 + 17) % 997
        if wide and variant is not None:
            rng = random.Random(93 + variant * 1000 + c.key)

            def word(rng=rng):
                return "".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 7)))

            def tags(rng=rng, word=word):
                return [
                    f"{word()}={rng.choice([word(), rng.randrange(100000)])}"
                    for _ in range(rng.randrange(4))
                ]

            alt.append(
                " ".join(
                    tags()
                    + [core + (f" id={rng.randrange(10000)}" if rng.random() < 0.75 else "")]
                    + tags()
                )
            )
            continue
        alt.append(
            c.state
            if variant is None
            else [core, f"{core} id={n}", f"trace={n} {core}", f"{core} log={n} tag=x"][
                (variant + c.key) % 4
            ]
        )
    b = batch(cases, "cuda", alternate=alt)
    b["features"] = torch.stack(
        [
            features(s, bind=bind)
            for c, a in zip(cases, alt, strict=True)
            for _ in range(5)
            for s in (c.state, a)
        ]
    ).cuda()
    return b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--filtered", action="store_true")
    parser.add_argument("--bound", action="store_true")
    args = parser.parse_args()
    args.filtered = args.filtered or args.bound
    wide = args.wide or args.filtered
    name = "bound" if args.bound else "filtered" if args.filtered else "robust"
    folder = Path(
        "runs/bound"
        if args.bound
        else "runs/filtered"
        if args.filtered
        else "runs/wide"
        if wide
        else "runs/robust"
    )
    folder.mkdir(parents=True, exist_ok=True)
    cases = [dossier(i) for i in SPLITS["train"]]
    batches = [
        make(cases[i : i + 16], v, wide, args.bound)
        for v in range(10 if wide else 4)
        for i in range(0, len(cases), 16)
    ]
    cal = make([dossier(i) for i in SPLITS["cal"]], bind=args.bound)
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = Hybrid(tiny(), name).cuda()
        if args.filtered:
            m.residual.fit_prior((c.state for c in cases), bind=args.bound)
        pretrain(m.generator.tokenizer, batches)
        train(m, batches.copy(), seed, 160, Weights(coherence=0.1))
        m.eval()
        with torch.no_grad():
            m.set_temperature(fit_temperature(predict(m, cal), cal))
        save_hybrid(m, folder / f"{name}-{seed}.pt")
        print(seed, flush=True)


if __name__ == "__main__":
    main()
