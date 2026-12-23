"""Support-only diagnostic. Keep translated siblings in one original partition."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, decoders, partitions
from align_fit import ROOT as ALIGN
from bridge_language import load_language, translations
from dispatch_latency import shuffled
from stride_fit import ROOT, training
from stride_language import interrupted, support

from akasha_model.ledger import SUPPORT
from akasha_model.locale_support import Language
from akasha_model.stride import joint_fit, localized
from akasha_model.turn_edge import EdgeDialogue
from akasha_model.turns import Speaker


class Identity:
    def filter(self, row):
        # Use the already paired rows without introducing any synthetic revisions.
        return row


def scores(rows, lang, base, linked, refit=None):
    raw, projected = [], []
    for row in rows:
        selected, x = lang(row, Identity())
        raw.append(x)
        projected.append(localized(selected["context"], x, lang))
    x = torch.tensor(raw, dtype=torch.float32)
    u = torch.tensor(projected, dtype=torch.float32)
    if refit is None:
        return u
    return torch.stack([x @ base, u @ linked, u @ refit], 0)


def target(rows):
    return torch.tensor([[q["label"] for q in r["questions"]] for r in rows])


def main(folder):
    parts = partitions(folder)
    options = decoders(parts["train"])[SUPPORT].options.cpu()
    views = {k: {s: support(g) for s, g in translations(parts, k).items()} for k in ("pt", "es")}
    old = load_language()
    with np.load(ROOT / "edges.npz", allow_pickle=False) as p:
        dialogue = EdgeDialogue(Speaker(p["speaker"]), p["start"], p["step"], edge=p["edge"])
        lang = Language(old.weights, dialogue, old.topic_weight)
    base = torch.load(ALIGN / "readouts.pt", weights_only=True, map_location="cpu")["mix"][SUPPORT]
    linked = torch.load(ROOT / f"fit-{SEEDS[0]}.pt", weights_only=True, map_location="cpu")[
        "weights"
    ][SUPPORT]["matrix"]
    xs = []
    for group in views.values():
        np.testing.assert_array_equal(target(group["train"]), target(support(parts["train"])))
        xs.append(scores(group["train"], lang, base, linked))
    en, y, soft = training(SUPPORT, support(parts["train"]))
    refit = joint_fit(torch.cat([en, *xs]), options, y.repeat(3, 1), soft.repeat(3, 1, 1))
    # One common convex weight vector. Each paired original has equal influence.
    grid = (
        torch.tensor(
            [(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)], dtype=torch.float32
        )
        / 4
    )
    losses = []
    for g in views.values():
        truth = (options[None] == target(g["cal"])[:, None]).all(2)
        candidates = scores(g["cal"], lang, base, linked, refit)
        z = torch.einsum("ij,jnk->ink", grid, candidates)
        losses.append(-(z.log_softmax(2) * truth[None]).sum(2).mean(1))
    weight = grid[torch.stack(losses).mean(0).argmin()]
    torch.save(dict(matrix=refit, weight=weight), ROOT / "local.pt")
    for language, g in views.items():
        for view, data in (
            ("normal", g["test"]),
            ("interrupted", list(interrupted(g["test"], 163))),
        ):
            y = target(data)
            for hidden, rows in ((False, data), (True, list(shuffled(data)))):
                candidates = scores(rows, lang, base, linked, refit)
                combined = torch.einsum("i,ink->nk", weight, candidates)
                for k, v in zip(
                    ("original", "projected", "refit", "combined"),
                    (*candidates, combined),
                    strict=True,
                ):
                    good = options[v.argmax(1)] == y
                    print(
                        json.dumps(
                            dict(
                                lang=language,
                                view=view,
                                hidden=hidden,
                                name=k,
                                n=len(rows),
                                exact=int(good.all(1).sum()),
                                fields=int(good.sum()),
                                topic=int(good[:, 1].sum()),
                                weights=weight.tolist(),
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
