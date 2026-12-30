"""Train only on fit rows. Cache official probabilities for offline selection."""

import argparse
import json
import random
from pathlib import Path

import torch
from continuous_fit import SEEDS
from continuous_transfer import chunks
from robust_fit import make

from akasha_model.decision import DecisionModel, TinyEncoder
from akasha_model.hybrid import Hybrid, save_hybrid, tiny
from akasha_model.hybrid_bench import (
    SPLITS,
    batch,
    canonical,
    fit_temperature,
    predict,
    train,
)
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.hybrid_codes import pretrain
from akasha_model.hybrid_loss import Weights
from akasha_model.robust import features
from akasha_model.routing import ARMS

OUT = Path("runs/routing")


def prose_batch(cases, v):
    alt = []
    for c in cases:
        rng = random.Random(c.key + 10000 * v)
        note = " ".join(
            rng.choices(
                "last record read file send draft yes no archived user allowed pending report".split(),
                k=rng.randint(3, 10),
            )
        )
        alt.append(f"{note}. {c.state}" if rng.random() < 0.5 else f"{c.state} {note}.")
    b = batch(cases, "cuda", alternate=alt)
    b["features"] = torch.stack(
        [
            features(s, bind=True)
            for c, a in zip(cases, alt, strict=True)
            for _ in range(5)
            for s in (c.state, a)
        ]
    ).cuda()
    return b


def synthetic():
    cases = [dossier(i) for i in SPLITS["train"]]
    batches = [
        prose_batch(cases[i : i + 16], v) if v % 2 else make(cases[i : i + 16], v, True, True)
        for v in range(10)
        for i in range(0, len(cases), 16)
    ]
    cal = make([dossier(i) for i in SPLITS["cal"]], bind=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = Hybrid(tiny(), "latent", 4).cuda()
        pretrain(m.generator.tokenizer, batches)
        train(m, batches.copy(), seed, 160, Weights(coherence=0.1))
        m.eval()
        with torch.no_grad():
            m.set_temperature(fit_temperature(predict(m, cal), cal))
        save_hybrid(m, OUT / f"latent-{seed}.pt")
        print(seed, flush=True)


def read(folder):
    def split(name):
        return [
            json.loads(r)
            for r in (folder / f"{name}.jsonl").read_text(encoding="utf8").splitlines()
        ]

    rows, test = split("train"), split("test")
    assert len(rows) == 1200 and len(test) == 400
    assert not {r["id"] for r in rows}.intersection(r["id"] for r in test)
    assert all(isinstance(r["context"], dict) for r in rows + test)
    return [r for i, r in enumerate(rows) if i % 6], rows[::12], rows[6::12], test


@torch.no_grad()
def cache(m, cal, held):
    m.eval()

    def pad(x, v):
        return torch.nn.functional.pad(x, (0, 5 - x.size(1)), value=v)

    logits = torch.cat([pad(predict(m, b), -1e4) for b in cal])
    cb = dict(
        target=torch.cat([pad(b["target"], 0.0) for b in cal]),
        qtype=torch.cat([b["qtype"] for b in cal]),
    )
    m.set_temperature(fit_temperature(logits, cb))
    probs = []
    for b in held:
        x = {k: v for k, v in b.items() if k not in ("label", "target")}
        probs.append(pad(canonical(predict(m, x).softmax(-1), x), 0.0))
    return dict(
        p=torch.cat(probs).reshape(-1, 5, 5).cpu(),
        target=torch.cat([pad(b["target"], 0.0) for b in held]).reshape(-1, 5, 5).cpu(),
        label=torch.cat([b["label"] for b in held]).reshape(-1, 5).cpu(),
    )


def official(folder):
    fit, cal, route, test = read(folder)
    training = chunks(fit, 4, 2)
    calibration = chunks(cal, 8, 1)
    held = chunks(route, 8, 1) + chunks(test, 8, 1)
    for seed in SEEDS:
        for name in ARMS:
            torch.manual_seed(seed)
            m = DecisionModel(
                TinyEncoder(hidden_size=32, layers=1, max_len=384, dropout=0.0),
                head_layers=0,
                option_pooling="marker_span_mean",
            ).cuda()
            if name != "v0":
                m = Hybrid(m, name, 4 if name == "latent" else 1).cuda()
                if name == "bound":
                    m.residual.fit_prior(row["context"] for row in fit)
                pretrain(m.generator.tokenizer, training, len(training))
            train(m, training.copy(), seed, 3 * len(training), Weights(coherence=0))
            torch.save(cache(m, calibration, held), OUT / f"official-{seed}-{name}.pt")
            print(seed, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.official:
        official(args.official)
    else:
        synthetic()
