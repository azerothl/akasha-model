"""Train event selection independently from the decision labels."""

import random

import torch
from distill_audit import load
from distill_fit import SPLITS, batch, difficult, dossier, features
from distill_verify import proposals
from ground_fit import OUT, SEEDS, temperature, tune, upgrade
from torch.nn import functional as F

from akasha_model.temporal import Resolver, pack, parse


def training_events(seed, n=4096):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        count = rng.randint(2, 5)
        records = [dossier(50000 + i * 5 + j).state for j in range(count)]
        stamps = sorted(rng.sample(range(1, 999), count))
        parts = []
        timed = i % 2 == 0
        for j, s in enumerate(records):
            if timed:
                part = f"time={stamps[j]} {s}"
                if j and rng.random() < 0.25:
                    part = f'archive="time={1000 + j} {s}"'
            elif j:
                part = rng.choice(["Prior record: ", "Past: ", "Expired: ", "Old message: "]) + s
            else:
                part = rng.choice(["", "Live: ", "Active record: "]) + s
            parts.append(part)
        if timed:
            eligible = [j for j, p in enumerate(parts) if p.startswith("time=")]
            winner = parts[max(eligible)]
        else:
            winner = parts[0]
        rng.shuffle(parts)
        e = parse(" | ".join(parts))
        assert not e.ambiguous and len(e.records) == count
        rows.append((pack(e), parts.index(winner)))
    return torch.stack([x for x, _ in rows]).cuda(), torch.tensor(
        [y for _, y in rows], device="cuda"
    )


def fit_ranker(seed):
    x, y = training_events(seed)
    torch.manual_seed(seed)
    m = Resolver().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.006)
    for _ in range(300):
        idx = torch.randint(len(y), (128,), device="cuda")
        loss = F.cross_entropy(m(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(m.state_dict(), OUT / f"resolver-{seed}.pt")


def set_temporal_limit(m, seed):
    from ground_audit import Temporal, schema
    from route_audit import views
    from shared_audit import cutoff

    m.resolver = Resolver().cuda()
    m.resolver.load_state_dict(
        torch.load(OUT / f"resolver-{seed}.pt", map_location="cuda", weights_only=True)
    )
    m.eval()
    reader = Temporal(m, schema(), [list("0123")])
    scores = [reader.predict(s)[2] for i in range(29000, 29064) for s in views(dossier(i)).values()]
    m.threshold.fill_(cutoff(scores))
    del m.resolver


def main(source_only=False):
    OUT.mkdir(exist_ok=True, parents=True)
    cases = [dossier(i) for i in SPLITS["train"]]
    batches = [difficult(cases[i : i + 16], v) for v in range(10) for i in range(0, len(cases), 16)]
    cases = [dossier(i) for i in SPLITS["cal"]]
    cal = batch(cases, "cuda", 1, canonical_choice=True)
    cal["features"] = (
        torch.stack([features(c.state, bind=True) for c in cases]).repeat_interleave(5, 0).cuda()
    )
    for seed in SEEDS:
        if not source_only:
            fit_ranker(seed)
        torch.manual_seed(seed)
        m = upgrade(load(seed, variant="verified-control"), menu=not source_only)
        tune(m, batches, seed, 100)
        temperature(m, [cal])
        p, c, y, w = proposals(m, 32000, 4096, True)
        opt = torch.optim.AdamW(m.verifier.parameters(), lr=0.002)
        for _ in range(300):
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
        set_temporal_limit(m, seed)
        prefix = "role" if source_only else "sim"
        torch.save(m.state_dict(), OUT / f"{prefix}-{seed}.pt")
        print(seed, int(yc.sum()), m.threshold.item(), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source-only", action="store_true")
    main(parser.parse_args().source_only)
