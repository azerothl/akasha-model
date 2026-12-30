"""Downstream matched-budget comparison. Run after scale_warm.py."""

import argparse
import random
from pathlib import Path

import torch
from continuous_fit import SEEDS
from continuous_transfer import chunks
from robust_fit import make
from route_fit import cache, prose_batch, read
from scale_data import ROOT
from scale_warm import base
from shared_fit import predict

from akasha_model.balanced import Balanced
from akasha_model.hybrid import tiny
from akasha_model.hybrid_bench import SPLITS, batch, fit_temperature, train
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.hybrid_codes import pretrain
from akasha_model.hybrid_loss import Weights
from akasha_model.robust import features

SIZES = (0, 20000, 100000)


def synth(cases, v):
    if v % 4 == 0:
        rng = random.Random(378 * v + cases[0].key)
        notes = [
            "Saved record mentions draft and read.",
            "History says send was allowed.",
            "Last entry says yes for the file.",
            "An earlier message asked to send the draft.",
            "Old context included yes and no.",
        ]
        alt = [f"{c.state} {rng.choice(notes)}" for c in cases]
        b = batch(cases, "cuda", alternate=alt)
        b["features"] = torch.stack(
            [
                features(s, bind=True)
                for c, a in zip(cases, alt, strict=True)
                for _ in range(5)
                for s in (c.state, a)
            ]
        ).cuda()
    elif v % 2:
        b = prose_batch(cases, v)
    else:
        b = make(cases, v, True, True)
    b["veto"] = torch.tensor([c.veto for c in cases], device="cuda")
    return b


def model(seed, size, *, official=False, authorization=False):
    torch.manual_seed(seed)
    m = Balanced(base() if official else tiny(), authorization=authorization)
    if size:
        weights = torch.load(ROOT / f"warm-{size}-{seed}.pt", map_location="cpu", weights_only=True)
        if not official:
            key = "base.encoder.position.weight"
            weights[key] = weights[key][:160]
        m.load_state_dict(weights)
    return m.cuda()


def fit(m, batches, steps, seed):
    batches = batches.copy()
    rng = random.Random(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, fused=True)
    for i in range(steps):
        if i % len(batches) == 0:
            rng.shuffle(batches)
        loss = m.loss(batches[i % len(batches)])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    m.eval()


def run(root, factory, augment, calibrate=None):
    root.mkdir(exist_ok=True, parents=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path)
    folder = parser.parse_args().official
    if folder:
        fit_rows, cal, route, test = read(folder)
        training = chunks(fit_rows, 4, 2)
        calibration = chunks(cal, 8, 1)
        held = chunks(route, 8, 1) + chunks(test, 8, 1)
        states = [r["context"] for r in fit_rows]
    else:
        cases = [dossier(i) for i in SPLITS["train"]]
        states = [c.state for c in cases]
        training = [
            augment(cases[i : i + 16], v) for v in range(10) for i in range(0, len(cases), 16)
        ]
        cal = make([dossier(i) for i in SPLITS["cal"]], bind=True)
    for seed in SEEDS:
        if folder:
            torch.manual_seed(seed)
            m = base().cuda()
            train(m, training.copy(), seed, 3 * len(training), Weights(coherence=0))
            torch.save(cache(m, calibration, held), root / f"official-v0-{seed}.pt")
        for size in SIZES:
            m = factory(seed, size, official=folder is not None, authorization=folder is None)
            m.residual.fit_prior(states, bind=True)
            pretrain(m.generator.tokenizer, training, len(training) if folder else 160)
            torch.manual_seed(seed + 1)
            fit(m, training, 3 * len(training) if folder else 160, seed)
            if folder:
                result = predict(m, calibration, held)
                torch.save(m.state_dict(), root / f"model-{size}-{seed}.pt")
            else:
                with torch.no_grad():
                    m.set_temperature(fit_temperature(m(cal, 5, 2)[0], cal))
                if calibrate:
                    calibrate(m)
                result = m.state_dict()
            torch.save(result, root / f"{'official-' if folder else ''}{size}-{seed}.pt")
            print(seed, size, flush=True)


if __name__ == "__main__":
    run(ROOT, model, synth)
