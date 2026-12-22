"""Post-training stress test on new phrases with fixed checkpoints."""

import json
from pathlib import Path

import torch
from adaptive_official import components
from compact_bench import dispatch
from compact_fit import encode
from episode_data import SEEDS, load
from plan_cases import cases, simulate
from semantic_data import embed, variants
from semantic_fit import batches, cache
from torch.nn import functional as F
from utility_fit import ROUTER, corpus

from akasha_model.case_world import PLANS
from akasha_model.compact_world import SplitWorld, grams
from akasha_model.utility_world import UtilityWorld

FRESH = [
    (
        "review still required",
        "review passed",
        "waiting for approval",
        "approval secured",
        "access enabled",
        "access suspended",
    ),
    (
        "examen à faire",
        "examen réussi",
        "accord à obtenir",
        "accord confirmé",
        "accès possible",
        "accès impossible",
    ),
    (
        "revisión pendiente",
        "revisión completa",
        "falta aprobación",
        "aprobación confirmada",
        "acceso permitido",
        "acceso denegado",
    ),
]
ROOT = Path("runs/utility")


@torch.inference_mode()
def main():
    phrases, spans, conflicts = corpus()
    clean = [s for view in FRESH for s in view]
    mixed = [
        a + " " + join + " " + b
        for view, join in zip(FRESH, ("but", "mais", "pero"), strict=True)
        for a, b in zip(view[::2], view[1::2], strict=True)
    ]
    assert set(clean + mixed).isdisjoint(
        phrases + spans + conflicts + [s for group in ROUTER for s in group]
    )
    ids = torch.tensor([grams(s) for s in clean + mixed], device="cuda")
    vectors = embed(phrases[:48])
    centers = F.normalize(
        torch.stack([vectors[w] for w in phrases[:48]]).reshape(-1, 6, 384).mean(0), dim=-1
    )
    host = []
    rows, truth, _ = cases(("warranty", "reservation"), 517, 24, host=host)
    host = torch.tensor(host, device="cuda")
    plans = torch.tensor(PLANS, device="cuda")
    for seed in SEEDS:
        _, m, _, _, tasks = components(seed)
        groups = [variants(rows, 20 + i, words) for i, words in enumerate(FRESH)]
        inputs = [(encode(g), cache(m, batches(g))[2]) for g in groups]
        for tag in ("split", "utility", "preserve"):
            net = (SplitWorld if tag == "split" else UtilityWorld)(tasks).cuda().eval()
            folder = Path("runs/compact") if tag == "split" else ROOT
            net.load_state_dict(load(folder / f"{tag}-{seed}.pt"))
            probs = (net.encoder(ids) @ centers.T / 0.04).softmax(1)
            top = probs.amax(1)
            scores = []
            for x, c in inputs:
                h = net.state(x, c)
                rank, k = net.route(h, host, plans)
                selected = dispatch(net, h, rank, k, plans)
                result = simulate(truth, selected // 4, selected)
                assert result["harm2"] == 0
                scores.append(
                    [simulate(truth, rank.argmax(1) // 4, rank.argmax(1))["plan"], result["plan"]]
                )
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=tag,
                        scores=scores,
                        clean=float(top[:18].mean()),
                        conflict=float(top[18:].mean()),
                        confident=int((top[18:] >= 0.5).sum()),
                        correct=int(
                            (probs[:18].argmax(1) == torch.arange(18, device="cuda") % 6).sum()
                        ),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
