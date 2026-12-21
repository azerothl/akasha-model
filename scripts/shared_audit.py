"""Fresh CUDA decisions and risk calibration against V0 and learned dispatch."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from continuous_fit import SEEDS
from continuous_latency import schema
from continuous_quality import load
from robust_audit import gpu, runner
from route_audit import views
from shared_fit import OUT

from akasha_model.hybrid_bench import assess, dossier, paired, questions
from akasha_model.routing import ARMS, Router
from akasha_model.selective import confidence
from akasha_model.shared import PreparedShared, load_shared


def readers(seed):
    models = {
        k: load(Path("runs") / folder, k, seed, "cuda")
        for k, folder in zip(ARMS, ["continuous", "bound", "routing"], strict=True)
    }
    experts = {k: runner(m, True)[0].probabilities for k, m in models.items()}
    policy = Router.load(f"runs/routing/router-{seed}.json")

    def score(s, old=False):
        k = policy.select(s) if old else "v0"
        p = experts[k](s)
        return p, ARMS.index(k), 1 - confidence(p).item()

    funcs = {"v0": score, "previous": lambda s: score(s, True)}
    for name in ("shared", "ncm"):
        m = load_shared(OUT / f"{name}-{seed}.pt", "cuda")
        r = PreparedShared(m, schema(), [list("0123")], graph=True)
        funcs[name] = r.predict
    return funcs


def risk_report(errors, risks, keep):
    return dict(
        risk_brier=float(np.mean((errors - risks) ** 2)),
        estimated=float(risks.mean()),
        kept=int(keep.sum()),
        kept_correct=int((keep & ~errors).sum()),
    )


def cutoff(risks):
    return float(np.quantile(risks, 0.95, method="higher"))


@torch.inference_mode()
def synthetic(timing, *, factory=readers, start=14000, calibration=13000):
    cases = [dossier(i) for i in range(start, start + 512)]
    target = torch.tensor(
        [[q["target"] + [0.0] * (5 - len(q["target"])) for q in questions(c)] for c in cases]
    )
    states = {key: [views(c)[key] for c in cases] for key in views(cases[0])}
    for seed in SEEDS:
        gpu()
        funcs = factory(seed)
        if timing:
            keys = list(funcs)
            for tag in ("clean", "mix"):
                times = {k: [] for k in keys}
                for i in range(-32, len(cases)):
                    j = (i // 8 + i) % len(keys)
                    s = states["clean" if tag == "clean" else list(states)[i % len(states)]][i]
                    for name in keys[j:] + keys[:j]:
                        start = perf_counter()
                        p, _, _ = funcs[name](s)
                        assess(cases[i], p)
                        if i >= 0:
                            times[name].append((perf_counter() - start) * 1000)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            bench=tag,
                            ms={k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()},
                        )
                    ),
                    flush=True,
                )
            gpu()
            continue
        for name, fn in funcs.items():
            limit = cutoff(
                [
                    fn(s)[2]
                    for i in range(calibration, calibration + 64)
                    for s in views(dossier(i)).values()
                ]
            )
            results = {}
            reader = getattr(fn, "__self__", None)
            for key, strings in states.items():
                probs, arms, risks = zip(*(fn(s) for s in strings), strict=True)
                p = torch.stack(probs)
                if key == "clean":
                    base = p
                a = [assess(c, x) for c, x in zip(cases, p, strict=True)]
                errors = np.array([not r["exact"] for r in a])
                ready = np.array([r["ready"] for r in a])
                wrong = np.array([r["false_ready"] for r in a])
                risks = np.asarray(risks)
                keep = risks <= limit
                results[key] = dict(
                    exact=1 - errors.mean(),
                    changes=int((base.argmax(-1) != p.argmax(-1)).any(-1).sum()),
                    brier=float((p - target).square().sum(-1).mean()),
                    ready=int(ready.sum()),
                    wrong=int(wrong.sum()),
                    false_ready_brier=float(np.mean((wrong - risks) ** 2)),
                    retained=int(ready[keep].sum()),
                    false_kept=int(wrong[keep].sum()),
                    usage=np.bincount(arms, minlength=3).tolist(),
                    **risk_report(errors, risks, keep),
                )
                if getattr(getattr(reader, "model", None), "authorization", False):
                    # The score targets gate mistakes, not tuple errors.
                    del results[key]["risk_brier"]
                else:
                    del results[key]["false_ready_brier"]
            if isinstance(reader, PreparedShared):
                menus = schema()
                for q in menus[:2]:
                    q["options"] = list(reversed(q["options"]))
                m = fn.__self__.model
                raw = PreparedShared(
                    m, schema(), [list("0123")], graph=True, canonical_choice=False
                )
                rev = PreparedShared(m, menus, [list("0123")], graph=True, canonical_choice=False)
                changes = 0
                for c in cases:
                    x = raw.predict(c.state)[0]
                    y = rev.predict(c.state)[0]
                    y[0] = y[0].flip(0)
                    y[1, :2] = y[1, :2].flip(0)
                    changes += int((x.argmax(-1) != y.argmax(-1)).any())
                results["perm"] = changes
            pairs = [
                (
                    x[3].argmax().item(),
                    fn(c.state.replace("access=yes ", "access=not allowed "))[0][3].argmax().item(),
                )
                for c, x in zip(cases, base, strict=True)
                if "access=yes " in c.state
            ]
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=name,
                        limit=limit,
                        permissions=[pairs.count((1, 0)), len(pairs)],
                        **results,
                    )
                ),
                flush=True,
            )


def official(
    folder,
    *,
    names=("v0", "shared", "ncm"),
    root=OUT,
    prefix="official-v2-",
    comparisons=(("shared", "v0"), ("ncm", "v0"), ("ncm", "shared")),
):
    from route_fit import read

    test = read(folder)[-1]
    workflows = np.array([r["workflow"] for r in test])
    scores = {}
    for seed in SEEDS:
        for name in names:
            data = torch.load(
                root / f"{prefix}{name}-{seed}.pt", weights_only=True, map_location="cpu"
            )
            p = data["p"]
            risk = data.get("risk", 1 - confidence(p)).numpy()
            t = cutoff(risk[:100])
            hits = (p.argmax(-1) == data["label"])[100:].numpy()
            exact = hits.all(1)
            scores.setdefault(name, []).append(exact.astype(float))
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=name,
                        exact=exact.mean(),
                        field=hits.mean(),
                        brier=float((p - data["target"])[100:].square().sum(-1).mean()),
                        workflow={w: hits[workflows == w].mean() for w in sorted(set(workflows))},
                        usage=data["arm"][100:].bincount(minlength=3).tolist()
                        if "arm" in data
                        else None,
                        **risk_report(~exact, risk[100:], risk[100:] <= t),
                    )
                )
            )
    for a, b in comparisons:
        print(
            json.dumps(
                dict(comparison=[a, b], delta=paired(np.mean(scores[a], 0) - np.mean(scores[b], 0)))
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.official:
        official(args.official)
    else:
        synthetic(args.timing)
