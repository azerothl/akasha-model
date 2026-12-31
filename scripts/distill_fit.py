"""Distill the existing 20k four-step teacher into one continuous exit."""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import torch
from concept_fit import difficult
from concept_warm import ROOT as PREVIOUS
from scale_fit import SEEDS, Weights, base, cache, chunks, read, tiny, train

from akasha_model.concept import Concept
from akasha_model.distilled import Student
from akasha_model.hybrid_bench import SPLITS, batch, fit_temperature
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.robust import features

ROOT = Path("runs/distilled")


def original(seed, official):
    m = Concept(base() if official else tiny(), authorization=not official)
    name = ("model-" if official else "") + f"20000-{seed}.pt"
    m.load_state_dict(torch.load(PREVIOUS / name, map_location="cpu", weights_only=True))
    return m.cuda().eval()


def balanced(rows):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["workflow"]].append(row)
    rng = random.Random(137)
    for group in tasks.values():
        rng.shuffle(group)
    return [row for group in zip(*tasks.values(), strict=True) for row in group]


def fit(teacher, batches, seed, steps, official=False, *, transfer=0.25):
    torch.manual_seed(seed)
    teacher.set_temperature(torch.ones(3))
    m = Student(base() if official else tiny(), authorization=teacher.authorization).cuda()
    missing, extra = m.load_state_dict(teacher.state_dict(), strict=False)
    assert not extra and all(
        k.startswith(("generator.detail", "generator.centres", "threshold", "verifier."))
        for k in missing
    )
    m.generator.tokenizer.requires_grad_(False)
    m.generator.fit_book(batches)
    examples = []
    with torch.no_grad():
        for b in batches:
            x, c = teacher.encode_context(b)
            deep = teacher.exit_logits(b, x, c, 2)
            examples.append((b, deep, m.generator.targets(b)[0]))
    opt = torch.optim.AdamW(m.parameters(), lr=0.00065, fused=True)
    rng = random.Random(seed)
    for step in range(steps):
        if step % len(examples) == 0:
            rng.shuffle(examples)
        loss = m.distill(*examples[step % len(examples)], transfer=transfer)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return m.eval()


@torch.no_grad()
def temperature(m, cal):
    def pad(x, v):
        return torch.nn.functional.pad(x, (0, 5 - x.size(1)), value=v)

    scores = torch.cat([pad(m.filter(b)[0], -1e4) for b in cal])
    b = dict(
        qtype=torch.cat([b["qtype"] for b in cal]),
        target=torch.cat([pad(b["target"], 0.0) for b in cal]),
    )
    m.set_temperature(fit_temperature(scores, b))


def official(folder, ablate=False):
    rows, cal, risk, test = read(folder)
    ordered = balanced(rows)
    batches = chunks(ordered, 4, 2)
    for i, b in enumerate(batches):
        w = torch.tensor(
            [
                1.6 if row["workflow"] == "invoice_processing" else 1.0
                for row in ordered[4 * i : 4 * i + 4]
            ],
            device="cuda",
        )
        b["weight"] = (w / w.mean()).repeat_interleave(10)
    calibration = chunks(cal, 8, 1)
    held = chunks(risk, 8, 1) + chunks(test, 8, 1)
    if ablate:
        for seed in SEEDS:
            for name in ("no_teacher", "equal_weight"):
                train_rows = (
                    batches
                    if name == "no_teacher"
                    else [dict(b, weight=torch.ones_like(b["weight"])) for b in batches]
                )
                m = fit(
                    original(seed, True),
                    train_rows,
                    seed,
                    2 * len(batches),
                    True,
                    transfer=0.0 if name == "no_teacher" else 0.25,
                )
                temperature(m, calibration)
                torch.save(m.state_dict(), ROOT / f"{name}-{seed}.pt")
                print(name, seed, flush=True)
        return
    baseline = chunks(rows, 4, 2)
    for seed in SEEDS:
        torch.manual_seed(seed)
        v0 = base().cuda()
        train(v0, baseline.copy(), seed, 3 * len(baseline), Weights(coherence=0))
        torch.save(cache(v0, calibration, held), ROOT / f"official-v0-{seed}.pt")
        m = fit(original(seed, True), batches, seed, 2 * len(batches), True)
        temperature(m, calibration)
        torch.save(m.state_dict(), ROOT / f"model-{seed}.pt")
        print(seed, flush=True)


def synthetic(ablate=False):
    prefix = "control" if ablate else "filter"
    cases = [dossier(i) for i in SPLITS["train"]]
    batches = [difficult(cases[i : i + 16], v) for v in range(10) for i in range(0, len(cases), 16)]
    for b in batches:
        b["weight"] = 1.0
    cases = [dossier(i) for i in SPLITS["cal"]]
    cal = batch(cases, "cuda", 1, canonical_choice=True)
    cal["features"] = (
        torch.stack([features(c.state, bind=True) for c in cases]).repeat_interleave(5, 0).cuda()
    )
    for seed in SEEDS:
        m = fit(original(seed, False), batches, seed, 120, transfer=0.0 if ablate else 0.25)
        temperature(m, [cal])
        torch.save(m.state_dict(), ROOT / f"{prefix}-{seed}.pt")
        print(seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path)
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    folder = args.official
    ROOT.mkdir(exist_ok=True, parents=True)
    if folder:
        official(folder, args.ablate)
    else:
        synthetic(args.ablate)
