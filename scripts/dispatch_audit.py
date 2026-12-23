"""Frozen depth controls and retrospective branch ceilings, with no fitting or timing."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from dispatch_official import ARMS, ROOT, TAGS, build
from jointcast_report import records
from relay_official import inputs, labels
from stream_official import paired_intervals


def force(prep, base, h):
    def run(svc, name, row, b, live):
        _, payload = prep(svc, base + "_mix", row, b, live)
        return base + str(h), payload

    return run


@torch.no_grad()
def main(folder):
    parts, ds, items = inputs(folder)
    reference = records(ROOT / "official.txt")
    y, _ = labels(parts["test"], ds)
    paired = defaultdict(list)
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], parts["train"])
        prep = svc.preparers["dynamic"]
        for base in ("small", "large"):
            for h in range(3):
                svc.preparers[base + str(h)] = force(prep, base, h)
        arms = tuple(svc.preparers)
        svc.experiment.base = arms
        out, _, routes = svc.run(items["test"], arms)
        hits = {}
        for name, result in out.items():
            correct = result[:, :5] == y
            exact = correct.all(1)
            if name in ARMS:
                (ref,) = [r for r in reference if r.get("arm") == TAGS[name] and r["seed"] == seed]
                assert (exact.sum(), correct.sum()) == (ref["hits"], ref["fields"])
            hits[name] = exact
            paired[name].append(exact.astype(float))
            print(
                json.dumps(
                    dict(seed=seed, arm=name, hits=int(exact.sum()), fields=int(correct.sum()))
                )
            )
        # Verify the selected graph result against its fixed, uncalibrated counterpart.
        for name in ("routed", "dynamic", "adaptive_small", "adaptive_large"):
            mapping = {"head": "head_small", "small3": "small_mix", "large3": "large_mix"}
            direct = np.stack([out[mapping.get(k, k)][i] for i, k in enumerate(routes[name])])
            np.testing.assert_allclose(out[name], direct, rtol=1e-5, atol=1e-5)
        for k, b in (
            ("head_large", "head_small"),
            ("routed", "head_large"),
            ("dynamic", "routed"),
            ("adaptive_large", "large_mix"),
            ("adaptive_small", "small_mix"),
        ):
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        change=[k, b],
                        gain=int((hits[k] & ~hits[b]).sum()),
                        loss=int((~hits[k] & hits[b]).sum()),
                    )
                )
            )
        for name, options in (("branch", ("head_small", "small_mix", "large_mix")), ("all", arms)):
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        oracle=name,
                        hits=int(np.stack([hits[k] for k in options]).any(0).sum()),
                    )
                ),
                flush=True,
            )
        del svc
    paired_intervals(
        paired,
        [("head_large", "head_small"), ("adaptive_small", "small0"), ("adaptive_large", "large0")],
        ds,
        parts["test"],
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
