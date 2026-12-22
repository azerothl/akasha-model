"""Check a fixed 0.95 threshold on new event streams without fitting or selection."""

import json

import torch
from adaptive_official import components
from episode_data import SEEDS, load
from event_data import vectors
from history_cases import generate
from history_fit import DEST, memory
from history_risk import evaluate, pooled

from akasha_model.history_fusion import NativeStudent
from akasha_model.risk_bound import upper


@torch.no_grad()
def main():
    groups = generate("confirm")
    table = vectors([rows for _, a, b, *_ in groups for rows in (a, b)])
    for seed in SEEDS:
        v, m, _, _, tasks = components(seed)
        net = memory(seed, tasks)
        student = NativeStudent().cuda().eval()
        student.load_state_dict(load(DEST / f"student-{seed}.pt"))
        out = [evaluate(seed, "confirm", g, v.eval(), m, net, student, table) for g in groups]
        for arm in ("teacher", "native"):
            params = load(DEST / f"risk-{arm}-{seed}.pt")
            x, bad, valid = pooled(out, arm)
            w = params["weight"]
            score = 1 - (((x - params["mu"]) / params["std"]) @ w[:-1] + w[-1]).sigmoid()
            for policy, threshold in (("original", params["threshold"]), ("fixed", 0.95)):
                keep = valid & (score >= threshold)
                n, errors = int(keep.sum()), int((bad & keep).sum())
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            arm=arm,
                            policy=policy,
                            threshold=threshold,
                            total=len(valid),
                            accepted=n,
                            errors=errors,
                            upper=upper(errors, n, 0.05),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
