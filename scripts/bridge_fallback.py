"""Apply learned language evidence to the two unchanged historical relays."""

import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_latency import restore
from bridge_audit import run
from bridge_language import load_language, translations
from dispatch_latency import shuffled
from dispatch_official import build, load_policy
from relay_official import inputs

from akasha_model.ledger import SUPPORT

ARMS = ("head_small", "head_large")


class Localized:
    def __init__(self, prep, language):
        self.prep = prep
        self.language = language

    def __call__(self, svc, name, row, b, live):
        if row["workflow"] != SUPPORT or row.get("locale") not in ("pt", "es"):
            return self.prep(svc, name, row, b, live)
        _, x = self.language(row, self.prep.selector.editions)
        self.prep.view[:] = x
        return "head", dict(business=self.prep.gpu.copy_(self.prep.page, non_blocking=True))


@torch.no_grad()
def main(folder):
    parts, ds, items = inputs(folder)
    lang = load_language()
    paired = {k: translations(parts, k)["test"] for k in ("pt", "es")}
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], parts["train"])
        prep = svc.preparers["head_small"]
        prep.raw = True
        svc.preparers = dict.fromkeys(ARMS, Localized(prep, lang))
        params = load_policy(seed)["models"]
        fitted = {k: restore(params[k]) for k in ARMS}
        original, _, _ = svc.run(items["test"], ARMS, live=True, fitted=fitted)
        run(svc, seed, parts["test"], "clean", fitted, ARMS, original)
        for key, rows in paired.items():
            ref = run(svc, seed, rows, key, fitted, ARMS)
            check = run(svc, seed, list(shuffled(rows)), key + "_hidden", fitted, ARMS, ref)
            for k in ARMS:
                np.testing.assert_allclose(check[k], ref[k], atol=1e-5, rtol=1e-5)
            if seed == SEEDS[0]:
                # Ablate only the five topic logits. Keep trained cue weights fixed.
                lang.topic_weight = 0.0
                run(
                    svc,
                    seed,
                    [r for r in rows if r["workflow"] == SUPPORT],
                    key + "_no_sid",
                    fitted,
                    ("head_small",),
                )
                lang.topic_weight = 0.3
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
