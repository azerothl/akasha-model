"""Independent transfer tasks. Customer text only, never agent replies or future labels."""

import itertools
import re
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, decoders, partitions
from blend_cases import unique
from blend_data import records
from blend_outcomes import evaluate, parents
from torch.nn import functional as F

from akasha_model.history_fusion import trigrams


def tickets():
    # Keep the publisher's held partition intact. Score new unique text separately.
    for j, key in enumerate(("it-train", "it-test")):
        for r in records(key, "text", "label"):
            yield j, r["text"], (r["label"],)


def orders():
    category = "missing_item late_delivery cold_food wrong_order payment_issue refund_request courier_problem cancellation".split()
    for r in records(
        "delivery", "customer_message", "category", "urgency", "sentiment", "resolution"
    ):
        resolution = r["resolution"].casefold()
        yield (
            0,
            r["customer_message"],
            (
                category.index(r["category"]),
                ("low", "medium", "high").index(r["urgency"]),
                ("negative", "neutral", "positive").index(r["sentiment"]),
                int(bool(re.search(r"\brefund\w*", resolution))),
                int(bool(re.search(r"\bcredits?\b", resolution))),
            ),
        )


def readout(x, y, train, options, widths):
    # Fit the field likelihoods separately. No vocabulary or weights fitted outside train.
    x = torch.cat([x, x.new_ones(len(x), 1)], 1)
    w = x.new_zeros(x.size(1), sum(widths), requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.08)
    u = x[train]
    for _ in range(160):
        opt.zero_grad()
        out = (u @ w).split(widths, 1)
        nll = sum(F.cross_entropy(s, y[train, i], reduction="sum") for i, s in enumerate(out))
        loss = nll + 0.12 * w[:-1].square().sum()
        loss.backward()
        opt.step()
    scores = (x @ w.detach()).split(widths, 1)
    return sum(s[:, options[:, i]] for i, s in enumerate(scores))


def main(folder):
    ds = decoders(partitions(folder)["train"])
    for name, rows, widths in (("it", tickets(), (7,)), ("delivery", orders(), (8, 3, 3, 2, 2))):
        data = list(unique(rows, name == "it"))
        parts = [
            torch.tensor([i for i, (g, _, _) in enumerate(data) if g == j], device="cuda")
            for j in range(4)
        ]
        assert all(len(p) > 0 for p in parts)
        options = list(itertools.product(*(range(v) for v in widths)))
        index = {v: i for i, v in enumerate(options)}
        y = torch.tensor([v for _, _, v in data], device="cuda")
        labels = torch.tensor([index[v] for _, _, v in data], device="cuda")
        opts = torch.tensor(options, device="cuda")

        def segments(text):
            mid = len(text) // 2
            return text[:mid], text[mid:], text

        ids = torch.tensor(
            [[trigrams(v, 128) for v in segments(text)] for _, text, _ in data], device="cuda"
        )
        for seed in SEEDS:
            for base, model in parents(ds, seed):
                with torch.no_grad():
                    seq = torch.cat([model.net.encoder(v) for v in ids.split(256)])
                    future = torch.cat([model.forecast(x, 3) for x in seq.split(256)])
                for arm, x in (
                    ("history", seq.flatten(1)),
                    ("latent", torch.cat([seq.flatten(1), future], 1)),
                ):
                    z = readout(x, y, parts[0], opts, widths)
                    evaluate(z, labels, parts, opts, source=name, parent=base, seed=seed, arm=arm)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
