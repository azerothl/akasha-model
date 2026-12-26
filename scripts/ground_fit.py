"""Continue from no-teacher checkpoints. No distillation or test supervision."""

import argparse
import random
from pathlib import Path

import torch
from distill_audit import load
from distill_fit import (
    SEEDS,
    Weights,
    balanced,
    base,
    cache,
    chunks,
    read,
    temperature,
    tiny,
    train,
)

from akasha_model.grounded import Grounded, objective, provenance

OUT = Path("runs/grounded")


def upgrade(old, official=False, *, menu=True):
    m = Grounded(base() if official else tiny(), authorization=old.authorization).cuda()
    missing, extra = m.load_state_dict(old.state_dict(), strict=False)
    assert not extra and all(
        k.startswith(("sources.", "project.", "generator.vote.", "generator.compatibility."))
        for k in missing
    )
    if not menu:
        m.generator = old.generator
    return m


def attach(batches, rows, size, views):
    for i, b in enumerate(batches):
        values = torch.stack([provenance(r["context"]) for r in rows[i * size : i * size + size]])
        b["source"] = values.repeat_interleave(5 * views, 0).cuda()
    return batches


def tune(m, batches, seed, steps):
    m.set_temperature(torch.ones(3))
    m.train()
    m.generator.tokenizer.requires_grad_(False)
    with torch.no_grad():
        data = [(b, m.generator.targets(b)[0]) for b in batches]
    rng = random.Random(seed)
    high = [
        p
        for k, p in m.named_parameters()
        if k.startswith(
            (
                "sources.",
                "project.",
                "generator.compatibility.",
                "generator.vote.",
                "generator.detail.",
            )
        )
    ]
    ids = {id(p) for p in high}
    opt = torch.optim.AdamW(
        [
            dict(params=high, lr=0.002),
            dict(params=[p for p in m.parameters() if id(p) not in ids], lr=0.00035),
        ],
        fused=True,
    )
    for i in range(steps):
        if i % len(data) == 0:
            rng.shuffle(data)
        loss = objective(m, *data[i % len(data)])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return m.eval()


def official(folder, ablate, source_only=False):
    rows, cal, risk, test = read(folder)
    ordered = balanced(rows)
    batches = attach(chunks(ordered, 4, 2), ordered, 4, 2)
    plain = [{k: v for k, v in b.items() if k != "source"} for b in batches]
    calibration = chunks(cal, 8, 1)
    sourced = attach([dict(b) for b in calibration], cal, 8, 1)
    held = chunks(risk, 8, 1) + chunks(test, 8, 1)
    baseline = chunks(rows, 4, 2)
    for seed in SEEDS:
        if not ablate and not source_only:
            torch.manual_seed(seed)
            m = base().cuda()
            train(m, baseline.copy(), seed, 3 * len(baseline), Weights(coherence=0))
            torch.save(cache(m, calibration, held), OUT / f"official-v0-{seed}.pt")
        variants = ("continued", "menu") if ablate else ("grounded",)
        for variant in ("source",) if source_only else variants:
            torch.manual_seed(seed)
            m = load(seed, True, "no_teacher")
            if variant != "continued":
                m = upgrade(m, True, menu=variant != "source")
            sources = variant in ("grounded", "source")
            tune(m, batches if sources else plain, seed, 500)
            temperature(m, sourced if sources else calibration)
            torch.save(m.state_dict(), OUT / f"{variant}-{seed}.pt")
            print(seed, variant, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    official(args.official, args.ablate, args.source_only)
