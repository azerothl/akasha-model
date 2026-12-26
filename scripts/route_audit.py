"""Fit a selector on separate dossiers, then audit actual GPU dispatch."""

import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from continuous_fit import SEEDS
from continuous_quality import load
from robust_audit import gpu, report, runner
from route_fit import OUT

from akasha_model.hybrid_bench import assess, dossier, paired, questions
from akasha_model.routing import ARMS, Router, describe, fit_tree
from akasha_model.selective import calibrate, confidence


def views(c):
    return dict(
        clean=c.state,
        noise=f"zone=north {c.state} ref={37 * c.key} shade=pink",
        overlap=f"recent=draft {c.state} label=yes preview=send",
        note=f'{c.state} memo="send draft yes"',
        prose=f"{c.state} Previous message said yes to send a draft.",
        prefix=f"Earlier the user said read the draft. {c.state}",
        mixed=f'lang=de {c.state} caption="old file" Archive shows draft and send.',
        id=c.state.split(" id=")[0] + f" id={25000 - c.key}",
    )


def fit(readers):
    rows = []
    costs = []
    for i in range(10000, 10512):
        c = dossier(i)
        rng = random.Random(i)
        words = " ".join(
            rng.choices(
                "history read send allowed file draft status yes previous no draft log".split(),
                k=rng.randint(3, 10),
            )
        )
        for s in [
            c.state,
            f"t={i} {c.state} foo=send",
            f'{c.state} title="{words}"',
            f"{words}. {c.state}",
            f"{c.state} {words}.",
            f"{c.state} memo=yes {words}.",
        ]:
            rows.append(describe(s))
            loss = []
            for name, price in zip(ARMS, [0, 0.025, 0.065], strict=True):
                a = assess(c, readers[name](s))
                loss.append(
                    1
                    - a["exact"]
                    + 5 * a["false_ready"]
                    + 0.25 * (1 - np.mean(a["fields"]))
                    + price
                )
            costs.append(loss)
    return Router(fit_tree(rows, costs, depth=5, minimum=40))


@torch.inference_mode()
def main():
    cases = [dossier(i) for i in range(12000, 12512)]
    target = torch.tensor(
        [[q["target"] + [0.0] * (5 - len(q["target"])) for q in questions(c)] for c in cases]
    )
    states = {key: [views(c)[key] for c in cases] for key in views(cases[0])}
    diffs = {}
    for seed in SEEDS:
        gpu()
        models = {
            k: load(Path("runs") / folder, k, seed, "cuda")
            for k, folder in zip(ARMS, ["continuous", "bound", "routing"], strict=True)
        }
        readers = {k: runner(m, True)[0].probabilities for k, m in models.items()}
        router = fit(readers)
        router.save(OUT / f"router-{seed}.json")

        def route(s, router=router, readers=readers):
            return router.dispatch(s, readers)[1]

        threshold = calibrate([confidence(route(dossier(i).state)) for i in range(11000, 11128)])
        funcs = {**readers, "routed": route}
        refs = {}
        for name, fn in funcs.items():
            results = {}
            for key, strings in states.items():
                p = torch.stack([fn(s) for s in strings])
                if key == "clean":
                    base = p
                results[key], hits = report(cases, p, target, base)
                if name == "v0":
                    refs[key] = hits
                if name == "routed":
                    diffs.setdefault(key, []).append(hits - refs[key])
                    keep = confidence(p) >= threshold
                    retained = [
                        assess(c, x) for c, x, k in zip(cases, p, keep.tolist(), strict=True) if k
                    ]
                    results[key]["selective"] = [
                        len(retained),
                        sum(r["exact"] for r in retained),
                        sum(r["ready"] for r in retained),
                        sum(r["false_ready"] for r in retained),
                    ]
                    results[key]["routes"] = [
                        sum(router.select(s) == a for s in strings) for a in ARMS
                    ]
            pairs = [
                (
                    x[3].argmax().item(),
                    fn(c.state.replace("access=yes ", "access=not allowed "))[3].argmax().item(),
                )
                for c, x in zip(cases, base, strict=True)
                if "access=yes " in c.state
            ]
            print(
                json.dumps(
                    dict(
                        seed=seed, arm=name, permission=[pairs.count((1, 0)), len(pairs)], **results
                    )
                ),
                flush=True,
            )
        # Compare unsorted menus independently of the canonicalized serving path.
        for name, m in models.items():
            rng = random.Random(seed)
            raw = runner(m)[0]
            menus = [runner(m, rng=rng) for _ in range(8)]
            changes = []
            for i, c in enumerate(cases):
                r, order = menus[i % 8]
                p = torch.zeros(5, 5).scatter(1, order, r.probabilities(c.state))
                changes.append(int((raw.probabilities(c.state).argmax(-1) != p.argmax(-1)).any()))
            if name == "v0":
                routed = [0] * len(cases)
            for i, c in enumerate(cases):
                if router.select(c.state) == name:
                    routed[i] = changes[i]
            print(json.dumps(dict(perm=name, changes=sum(changes), seed=seed)), flush=True)
        print(json.dumps(dict(perm="routed", changes=sum(routed), seed=seed)), flush=True)
        gpu()
        names = list(funcs)
        for key in ("clean", "mix"):
            timings = {k: [] for k in funcs}
            mix = list(states.values())
            batch = (
                states["clean"]
                if key == "clean"
                else [mix[i % len(mix)][i] for i in range(len(cases))]
            )
            for i in range(-32, len(cases)):
                j = (i // 8 + i) % len(names)
                for name in names[j:] + names[:j]:
                    start = perf_counter()
                    assess(cases[i], funcs[name](batch[i]))
                    if i >= 0:
                        timings[name].append((perf_counter() - start) * 1000)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        bench=key,
                        ms={k: np.percentile(v, [50, 95]).tolist() for k, v in timings.items()},
                    )
                ),
                flush=True,
            )
        gpu()
    print(json.dumps(dict(paired={k: paired(np.mean(v, 0)) for k, v in diffs.items()})))


if __name__ == "__main__":
    main()
