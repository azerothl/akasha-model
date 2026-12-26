"""Check the frozen service from blind records and compare aligned language views."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_cases import generate
from align_latency import blind, restore
from align_official import Prepare as Legacy
from bridge_language import load_language, translations
from bridge_official import ARMS, NEW, build, load_policy, policy
from dispatch_language import variant
from dispatch_latency import audit_roles, shuffled
from relay_official import inputs, labels
from stream_official import GRID

from akasha_model.ledger import SUPPORT
from akasha_model.pattern_risk import PatternRisk
from akasha_model.risk_bound import certificate


def depth_control(svc, items, y, seed, baseline):
    # Compare zero and three for the SAME branch on each individual dossier.
    def force(prep, h):
        def run(svc, name, row, b, live):
            k, payload = prep(svc, "stopped", row, b, live)
            return ("head" if k == "head" else k[:-1] + str(h)), payload

        return run

    prep = svc.preparers["stopped"]
    forced = ("zero", "three")
    svc.experiment.base = (*ARMS, *forced)
    for k, h in zip(forced, (0, 3), strict=True):
        svc.preparers[k] = force(prep, h)
    out, _, _ = svc.run(items, forced)
    np.testing.assert_allclose(out["three"], baseline["learned"][:, :11], rtol=1e-5, atol=1e-5)
    hit = (baseline["stopped"][:, :5] == y).all(1)
    for k, z in out.items():
        correct = z[:, :5] == y
        print(
            json.dumps(
                dict(
                    seed=seed,
                    control=k,
                    exact=int(correct.all(1).sum()),
                    fields=int(correct.sum()),
                    gain=int((hit & ~correct.all(1)).sum()),
                    loss=int((~hit & correct.all(1)).sum()),
                )
            ),
            flush=True,
        )


def risk_groups(seed, svc, items, parts, fitted, base, *, arms=ARMS, adjusted=NEW):
    risk, _, _ = svc.run(items["risk"], arms, live=True, fitted=fitted)
    for split, pred in (("risk", risk), ("test", base)):
        y, domain = labels(parts[split], svc.ds)
        for k, raw in pred.items():
            score = raw[:, -7]
            correct = raw[:, :5] == y
            if k in adjusted:
                model = fitted[k][0]
                unadjusted = PatternRisk(model.field, model.joint).predict(
                    raw[:, 5], raw[:, 6:11], domain
                )[1]
            else:
                unadjusted = score
            for t, idx in zip(svc.ds, domain.T.astype(bool), strict=True):
                truth = correct[idx].all(1)
                m = dict(
                    seed=seed,
                    split=split,
                    task=t,
                    arm=k,
                    n=int(idx.sum()),
                    exact=int(truth.sum()),
                    fields=int(correct[idx].sum()),
                    brier=float(np.mean((truth - score[idx]) ** 2)),
                    base_brier=float(np.mean((truth - unadjusted[idx]) ** 2)),
                )
                if split == "risk":
                    cut, bounds = certificate(score[idx], ~truth, GRID, alpha=0.05 / len(svc.ds))
                    m.update(cut=cut, best=min(x[-1] for x in bounds))
                print(json.dumps(m), flush=True)


def run(svc, seed, rows, view, fitted, arms, reference=None):
    y, _ = labels(rows, svc.ds)
    req = []
    for r in rows:
        record = blind(r)
        if "locale" in r:
            record["locale"] = r["locale"]
        req.append((record, None, dict(native={}, base={})))
    out, cost, routes = svc.run(req, arms, live=True, fitted=fitted)
    support = np.array([r["workflow"] == SUPPORT for r in rows])
    for k, raw in out.items():
        correct = raw[:, :5] == y
        if view == "clean":
            np.testing.assert_allclose(raw, reference[k], atol=1e-5, rtol=1e-5)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    view=view,
                    arm=k,
                    n=len(rows),
                    exact=int(correct.all(1).sum()),
                    fields=int(correct.sum()),
                    changed=int((raw[:, :5] != reference[k][:, :5]).any(1).sum())
                    if reference is not None
                    else None,
                    support=int(correct[support].all(1).sum()),
                    topic=int(correct[support, 1].sum()),
                    ms=np.percentile(cost[k], [50, 95]).tolist(),
                    routes=dict(Counter(routes[k])),
                    accepted=int(raw[:, -6].sum()),
                    emitted=int((raw[:, -5:] >= 0).sum()),
                )
            ),
            flush=True,
        )
    return out


@torch.no_grad()
def main(folder):
    parts, ds, items = inputs(folder)
    clean = parts["test"]
    y = labels(clean, ds)[0]
    language = load_language()
    paired = {lang: translations(parts, lang)["test"] for lang in ("pt", "es")}
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], parts["train"])
        configs = load_policy(seed)["models"]
        fitted = {k: policy(c, restore(c) if k not in NEW else None) for k, c in configs.items()}
        base, _, _ = svc.run(items["test"], ARMS, live=True, fitted=fitted)
        risk_groups(seed, svc, items, parts, fitted, base)
        depth_control(svc, items["test"], y, seed, base)
        prep = svc.preparers["stopped"]
        prep.raw = prep.old.raw = True
        svc.preparers["v0"] = Legacy(None, raw=True)
        run(svc, seed, clean, "clean", fitted, ARMS, base)
        prep.language = language
        for lang, rows in paired.items():
            np.testing.assert_array_equal(labels(rows, ds)[0], y)
            arms = ("v0", "head_small", "head_large", "native_small", "stopped", "cautious")
            known = run(svc, seed, rows, lang, fitted, arms, base)
            hidden = list(shuffled(rows))
            if seed == SEEDS[0]:
                audit_roles(language.dialogue, rows, hidden, lang)
            run(svc, seed, hidden, lang + "_hidden", fitted, arms, known)
        if seed == SEEDS[0]:
            # Same deterministic support head for all seeds, tested on repeated speakers.
            cases = [r for r in generate(parts["train"], "test", 320) if r["workflow"] == SUPPORT]
            for lang in ("fr", "es", "pt"):

                def localized(hide, lang=lang, cases=cases):
                    for case in variant(cases, lang, hide):
                        msgs = [
                            {k: v for k, v in m.items() if k != "lang"}
                            for m in case["context"]["thread"]
                        ]
                        yield dict(case, context=dict(case["context"], thread=msgs), locale=lang)

                explicit, unknown = list(localized(False)), list(localized(True))
                audit_roles(language.dialogue, explicit, unknown, "repeat_" + lang)
                ref = run(svc, seed, explicit, "repeat_" + lang, fitted, ("native_small",))
                run(
                    svc, seed, unknown, "repeat_" + lang + "_hidden", fitted, ("native_small",), ref
                )
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
