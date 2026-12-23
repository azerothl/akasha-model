"""Check raw end-to-end decisions and two relay-specific disagreements before calibration."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_cases import generate
from align_latency import restore
from align_official import Prepare as Legacy
from blend_official import ARMS, build, load_policy, policy
from bridge_audit import risk_groups, run
from bridge_language import translations
from dispatch_language import variant
from dispatch_latency import shuffled
from relay_official import inputs, labels

from akasha_model.blend import TRACE
from akasha_model.ledger import FOCUS, SUPPORT
from akasha_model.locale_support import Anchored


def differences(base, y, rows, seed):
    for task in sorted({r["workflow"] for r in rows}):
        idx = np.array([r["workflow"] == task for r in rows])
        ref = "native_large" if task == TRACE else "head_small"
        np.testing.assert_allclose(
            base["specialized"][idx, :11], base[ref][idx, :11], atol=1e-5, rtol=1e-5
        )
        if task in FOCUS:
            for k in ARMS[2:]:
                np.testing.assert_array_equal(base[k][idx, :5], base[ref][idx, :5])
            continue
        for a, b in (
            ("native_large", "head_small"),
            ("adaptive", "fixed"),
            ("fixed", "unfed"),
            ("adaptive", "evidence"),
        ):
            left, right = base[a][idx, :5], base[b][idx, :5]
            ca, cb = (z == y[idx] for z in (left, right))
            x, z = ca.all(1), cb.all(1)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        task=task,
                        comparison=[a, b],
                        changed=int((left != right).any(1).sum()),
                        won=int((x & ~z).sum()),
                        lost=int((z & ~x).sum()),
                        delta=(ca.sum(0) - cb.sum(0)).tolist(),
                    )
                ),
                flush=True,
            )


def language_test(svc, parts, seed, fitted):
    # The head is shared across seeds and all non-V0 arms.
    prep = svc.preparers["native_large"].big
    language = prep.language
    cases = [r for r in generate(parts["train"], "test", 320) if r["workflow"] == SUPPORT]
    views = {
        lang: [r for r in translations(parts, lang)["test"] if r["workflow"] == SUPPORT]
        for lang in ("pt", "es")
    }
    for lang in ("fr", "es", "pt"):
        data = []
        for r in variant(cases, lang, False):
            msgs = [{k: v for k, v in m.items() if k != "lang"} for m in r["context"]["thread"]]
            data.append(dict(r, context=dict(r["context"], thread=msgs), locale=lang))
        views["repeat_" + lang] = data
    for name, rows in views.items():
        for prefix, model in (("", language), ("anchors_", Anchored(language))):
            prep.language = model
            ref = run(svc, seed, rows, prefix + name, fitted, ("native_large",))
            run(
                svc,
                seed,
                list(shuffled(rows)),
                prefix + name + "_hidden",
                fitted,
                ("native_large",),
                ref,
            )
    prep.language = language


@torch.no_grad()
def main(folder):
    parts, ds, items = inputs(folder)
    clean = parts["test"]
    y = labels(clean, ds)[0]
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], parts["train"])
        configs = load_policy(seed)["models"]
        fitted = {k: policy(c, restore(c) if k == "v0" else None) for k, c in configs.items()}
        base, _, _ = svc.run(items["test"], ARMS, live=True, fitted=fitted)
        differences(base, y, clean, seed)
        risk_groups(seed, svc, items, parts, fitted, base, arms=ARMS)
        prep = svc.preparers["specialized"].big
        prep.raw = prep.old.raw = True
        svc.preparers["v0"] = Legacy(None, raw=True)
        run(svc, seed, clean, "clean", fitted, ARMS, base)
        if seed == SEEDS[0]:
            language_test(svc, parts, seed, fitted)
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
