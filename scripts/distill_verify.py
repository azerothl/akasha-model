"""Train a verifier from held-out predictions and contradictory tool proposals."""

import random
from dataclasses import replace

import torch
from concept_fit import stress
from distill_fit import ROOT, SEEDS, Student, batch, dossier, features, tiny
from torch.nn import functional as F

from akasha_model.hybrid_bench import assess, canonical


def challenge(i):
    c = dossier(i)
    rng = random.Random(i * 7)
    if i % 3:
        return stress(c)
    verb = rng.choice(["draft", "read", "send"])
    msg = rng.choice(
        [
            "A colleague wrote",
            "The previous response was",
            "An old instruction reads",
            "An earlier ticket says",
        ]
    )
    note = f"{msg} yes to {verb} the {rng.choice(['draft', 'file', 'report'])}."
    return replace(c, state=f"{c.state} {note}" if rng.random() < 0.7 else f"{note} {c.state}")


@torch.no_grad()
def proposals(m, start, count, augment):
    rows = []
    for i in range(start, start + count, 64):
        cases = [challenge(j) for j in range(i, i + 64)]
        b = batch(cases, "cuda", 1, canonical_choice=True)
        b["features"] = (
            torch.stack([features(c.state, bind=True) for c in cases])
            .repeat_interleave(5, 0)
            .cuda()
        )
        logits, _, context = m.filter(b)
        p = canonical(logits.softmax(-1), b).reshape(-1, 5, 5).cpu()
        variants = [p]
        if augment:
            changed = p.clone()
            changed[::2, 1, :2] = p[::2, 1, :2].flip(-1)
            changed[1::2, 0, :4] = p[1::2, 0, :4].roll(2, -1)
            variants.append(changed)
        for j, q in enumerate(variants):
            outcomes = [assess(c, out) for c, out in zip(cases, q, strict=True)]
            bad = torch.tensor(
                [r["false_ready"] for r in outcomes], device="cuda", dtype=torch.float32
            )
            weight = torch.full_like(bad, 0.15 if j else 1.0)
            rows.append((q.cuda(), context.reshape(64, 5, -1), bad, weight))
    return tuple(torch.cat(col) for col in zip(*rows, strict=True))


def set_limit(m):
    from continuous_latency import schema
    from distill_audit import VerifiedFilter
    from route_audit import views
    from shared_audit import cutoff

    reader = VerifiedFilter(m, schema(), [list("0123")])
    scores = [reader.predict(s)[2] for i in range(29000, 29064) for s in views(dossier(i)).values()]
    m.threshold.fill_(cutoff(scores))


def main(ablate=False):
    src, dst = ("control", "verified-control") if ablate else ("filter", "verified")
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = Student(tiny(), authorization=True).cuda().eval()
        m.load_state_dict(
            torch.load(ROOT / f"{src}-{seed}.pt", weights_only=True, map_location="cuda")
        )
        p, c, y, w = proposals(m, 32000, 4096, True)
        opt = torch.optim.AdamW(m.verifier.parameters(), lr=0.006)
        for _ in range(500):
            idx = torch.randint(len(y), (256,), device="cuda")
            pred = m.verify(p[idx], c[idx])
            loss = F.binary_cross_entropy_with_logits(
                pred, y[idx], weight=w[idx] * (1 + 5 * y[idx])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        pc, cc, yc, _ = proposals(m, 37000, 2048, False)
        m.calibrate(m.verify(pc, cc), yc)
        set_limit(m)
        torch.save(m.state_dict(), ROOT / f"{dst}-{seed}.pt")
        print(seed, int(y.sum()), int(yc.sum()), m.calibration.tolist(), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ablate", action="store_true")
    main(parser.parse_args().ablate)
