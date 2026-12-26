"""Isolate source ranking from downstream decision accuracy."""

import json
import random

import torch
from ground_fit import OUT, SEEDS

from akasha_model.hybrid_bench import dossier
from akasha_model.temporal import Resolver, pack, parse, resolve


def examples(n=1024):
    rng = random.Random(741)
    for i in range(n):
        count = 2 + i % 5
        stamps = sorted(rng.sample(range(10000), count))
        parts = []
        for j, t in enumerate(stamps):
            s = dossier(80000 + i * 6 + j).state
            segment = f"revision={t} {s}"
            if j >= 2 and rng.random() < 0.25:
                segment = "Historical: " + segment
            else:
                gold = segment
            parts.append(segment)
        rng.shuffle(parts)
        yield parse("; ".join(parts)), parts.index(gold)


@torch.inference_mode()
def main():
    rows = list(examples())
    events, idx = zip(*rows, strict=True)
    truth = torch.tensor(idx)
    x = torch.stack([pack(e) for e in events])
    active = (x[..., 6] > 0) & (x[..., 0] == 0) & (x[..., 1] == 0)
    latest = x[..., 4].masked_fill(~active, -1).argmax(-1)
    print(
        json.dumps(
            dict(
                total=len(rows),
                latest=int((latest == truth).sum()),
                last=sum(i == len(e.records) - 1 for e, i in rows),
            )
        )
    )
    for seed in SEEDS:
        m = Resolver().cuda().eval()
        m.load_state_dict(
            torch.load(OUT / f"resolver-{seed}.pt", weights_only=True, map_location="cuda")
        )
        for steps in (0, 1, 2):
            scores = m(x.cuda(), steps).cpu()
            best = scores.masked_fill(~active, -1e4).argmax(1)
            picked = [resolve(e, s) for e, s in zip(events, scores, strict=True)]
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        steps=steps,
                        rank=int((best == truth).sum()),
                        kept=sum(v is not None for v in picked),
                        wrong=sum(
                            v is not None and v != e.records[i]
                            for v, (e, i) in zip(picked, rows, strict=True)
                        ),
                    )
                )
            )


if __name__ == "__main__":
    main()
