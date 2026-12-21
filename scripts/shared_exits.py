"""Counterfactual branch accuracy on the same synthetic states, offline only."""

import json
from dataclasses import replace

import numpy as np
import torch
from continuous_fit import SEEDS
from route_audit import views
from shared_fit import OUT

from akasha_model.hybrid_bench import assess, batch, dossier
from akasha_model.robust import features
from akasha_model.shared import load_shared


@torch.inference_mode()
def main():
    cases = [dossier(i) for i in range(14000, 14512)]
    models = {
        (name, seed): load_shared(OUT / f"{name}-{seed}.pt", "cuda")
        for seed in SEEDS
        for name in ("shared", "ncm")
    }
    for tag in views(cases[0]):
        data = [replace(c, state=views(c)[tag]) for c in cases]
        hits = {k: [] for k in models}
        for i in range(0, len(data), 32):
            chunk = data[i : i + 32]
            b = batch(chunk, "cuda", 1)
            b["features"] = (
                torch.stack([features(c.state, bind=True) for c in chunk])
                .repeat_interleave(5, 0)
                .cuda()
            )
            gold = b["target"]
            inputs = {
                k: v for k, v in b.items() if k not in ("label", "target", "valid", "valid_mask")
            }
            for k, m in models.items():
                scores, route, risk = m.outputs(inputs)
                good = (gold.gather(1, scores.argmax(-1)) > 0).reshape(-1, 5, 3).all(1)
                selected = good.gather(1, route.argmax(-1))
                safest = risk.argmin(-1)
                pick = good.gather(1, safest)
                active = torch.nn.functional.one_hot(safest.squeeze(-1), 3)
                risk_p = (
                    scores.reshape(-1, 5, 3, 5)
                    .gather(2, safest[:, None, :, None].expand(-1, 5, 1, 5))
                    .squeeze(2)
                    .softmax(-1)
                )
                wrong = torch.tensor(
                    [assess(c, p)["false_ready"] for c, p in zip(chunk, risk_p.cpu(), strict=True)]
                )
                hits[k].append(
                    torch.cat(
                        (
                            torch.cat((good, selected, good.any(1, keepdim=True), pick, active), 1)
                            .float()
                            .cpu(),
                            wrong[:, None],
                        ),
                        1,
                    ).numpy()
                )
        for (arm, seed), parts in hits.items():
            aggregate = np.concatenate(parts).mean(0)
            print(
                json.dumps(
                    dict(
                        arm=arm,
                        seed=seed,
                        tag=tag,
                        accuracy=dict(
                            zip(
                                ["fast", "filter", "latent", "policy", "oracle", "min_risk"],
                                aggregate[:6].tolist(),
                                strict=True,
                            )
                        ),
                        min_risk_usage=aggregate[6:9].tolist(),
                        min_risk_false_ready_rate=float(aggregate[9]),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
