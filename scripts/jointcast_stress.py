"""Perturb test contexts only. Measure answer changes and correctness separately."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from delta_latency import LocalEncoder
from history_fit import inputs as texts
from history_official import batches
from jointcast_official import build
from jointcast_views import variants
from relay_official import checked, inputs, labels
from stream_official import pack

from akasha_model.history_fusion import trigrams


@torch.no_grad()
def main(
    folder, *, factory=build, views=("order", "noise", "shift"), transform=variants, audit=None
):
    parts, ds, items = inputs(folder)
    source = parts["test"]
    y, _ = labels(source, ds)
    encoder = LocalEncoder()
    for view in views:
        rows = list(transform(source, view))
        assert np.array_equal(labels(rows, ds)[0], y)
        strings = texts(rows)
        ids = torch.tensor([trigrams(t) for t in strings], device="cuda").view(-1, 3, 384)
        vectors = torch.cat([encoder(strings[i : i + 24], 160) for i in range(0, len(strings), 24)])
        items[view] = pack(rows, batches(rows, (vectors.view(-1, 3, 384), ids)), ds)
    del encoder
    for seed in SEEDS:
        svc = factory(seed, ds, items["test"])
        clean, _, _ = checked(svc, items["test"])
        for view in views:
            perturbed, _, _ = checked(svc, items[view])
            if audit is not None:
                audit(seed, svc, view, items[view], perturbed)
            for name, out in perturbed.items():
                pred = out[:, :5]
                original = clean[name][:, :5]
                correct = (pred == y).all(1)
                before = (original == y).all(1)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            arm=name,
                            view=view,
                            n=len(pred),
                            exact=int(correct.sum()),
                            fields=int((pred == y).sum()),
                            changed=int((pred != original).any(1).sum()),
                            lost=int((before & ~correct).sum()),
                            gained=int((~before & correct).sum()),
                        )
                    ),
                    flush=True,
                )
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
