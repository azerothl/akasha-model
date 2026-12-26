"""Check frozen error forecasts per workflow without refitting on test outcomes."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from flow_official import RANKED, build, load_ranker, policy
from relay_official import checked, inputs, labels
from stream_official import calibration_inputs


def breakdown(output, expected, workflow, domains, risk=None):
    misses = (output[:, :5] != expected).sum(1)
    types = misses.clip(max=2)
    if risk is not None:
        _, prob = risk.probabilities(*calibration_inputs(output), domains)
    for i, name in enumerate(workflow):
        subset = domains[:, i].astype(bool)
        counts = np.bincount(types[subset], minlength=3)
        info = dict(
            workflow=name,
            n=int(subset.sum()),
            counts=counts.tolist(),
            errors=int(misses[subset].sum()),
        )
        if risk is not None:
            y = np.eye(3)[types[subset]]
            info.update(
                expected=prob[subset].sum(0).tolist(),
                brier=np.mean((prob[subset] - y) ** 2, axis=0).tolist(),
            )
        yield info


@torch.no_grad()
def main(folder):
    parts, ds, items = inputs(folder)
    truth, domains = labels(parts["test"], ds)
    for seed in SEEDS:
        ranker, state = load_ranker(seed)
        svc = build(seed, ds, items["test"], ranker)
        outputs, _, _ = checked(svc, items["test"])
        for arm, out in outputs.items():
            risk = policy(state["models"][arm], None)[0] if arm in RANKED else None
            for record in breakdown(out, truth, ds, domains, risk):
                print(json.dumps(dict(seed=seed, arm=arm, **record)), flush=True)
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
