"""Calibration-only policy selection and held-out adaptive replay."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from .hybrid import save_hybrid
from .hybrid_adaptive import Policy, adaptive
from .hybrid_bench import (
    Hybrid,
    Weights,
    assess,
    batch,
    canonical,
    fit_temperature,
    pretrain,
    summarize,
    tiny,
    train,
)


def conflict(p):
    a, _, r, ok, _ = p.argmax(-1).T
    return (r != torch.where(a == 4, 2, (a == 3).long())) | (ok != (a != 4))


def requests(cases, device):
    b = batch(cases, device)
    idx = torch.arange(len(cases) * 10).view(-1, 5, 2).transpose(1, 2).flatten()
    return {
        k: v[idx] if k != "links" else idx.argsort().to(device)[v].masked_fill(v < 0, -1)[idx]
        for k, v in b.items()
        if k not in ("valid", "valid_mask", "group_size", "label")
    }


def run(model, b, policy, t, *, offline=False):
    # Batched quality replay measures the policy, not one wall-clock deadline
    # shared by hundreds of independent requests. Zero-budget refusal still
    # applies. Real individual latency below uses the unchanged runtime clock.
    timing = {"clock": lambda: 0.0} if offline else {}
    logits, passes, stop = adaptive(model, b, 5, policy, t, conflict, **timing)
    return logits, passes, stop


def outputs(logits, b):
    return canonical(logits.softmax(-1), b).view(-1, 5, 5).cpu()


def audit(model, cases, b, policy, t, post):
    logits, passes, stop = run(model, b, policy, t, offline=True)
    if not passes.any():
        with torch.no_grad():
            logits = model.base.score_features(
                model.exchange(model.encode(b), b), b["marker_mask"], b["qtype"]
            )
    logits = logits / post[b["qtype"]][:, None]
    p = outputs(logits, b)
    cases = [c for c in cases for _ in range(2)]
    report, _ = summarize(cases, p, canonical(b["target"], b).view(-1, 5, 5).cpu())
    rows = [assess(c, x) for c, x in zip(cases, p, strict=True)]
    accepted = [r for r, s in zip(rows, stop.tolist(), strict=True) if not s]
    # A withheld tuple cannot count as a successful delivered decision.
    report["raw_exact"] = report["exact"] if passes.min() > 0 else None
    delivered = np.array(
        [int(not s and r["exact"]) for r, s in zip(rows, stop.tolist(), strict=True)]
    )
    hits = delivered.reshape(-1, 2).mean(1)
    report["exact"] = float(hits.mean())
    # Keep fields and risk for the underlying proposals. Delivered field hits
    # use the same denominator as exact, so withholding earns zero credit.
    report["delivered_fields"] = [
        sum(r["fields"][i] for r in accepted) / len(rows) for i in range(len(report["fields"]))
    ]
    report["delivered_risk"] = {}
    for threshold in report["risk"]:
        selected = [r for r in accepted if r["confidence"] >= threshold]
        report["delivered_risk"][threshold] = [
            len(selected) / len(rows),
            1 - sum(r["exact"] for r in selected) / len(selected) if selected else None,
        ]
    ready = sum(r["ready"] for r in accepted)
    false = sum(r["false_ready"] for r in accepted)
    report.update(
        passes=float(passes.float().mean()),
        coverage=len(accepted) / len(rows),
        ready=ready / len(rows),
        false_ready=false / len(rows),
        ready_risk=false / ready if ready else None,
        accepted_error=1 - sum(r["exact"] for r in accepted) / len(accepted) if accepted else None,
        confident_wrong=sum(r["confidence"] >= 0.9 and not r["exact"] for r in accepted),
    )
    return report, hits


@torch.inference_mode()
def calibrate(model, cal, device):
    if len(cal) != 64:
        raise ValueError("expected separate calibration cohorts of 24, 24 and 16 cases")
    fit, select, post = cal[:24], cal[24:48], cal[48:]
    b = requests(fit, device)
    t = torch.ones(2, 3, device=device)
    for i in range(2):
        # Force all rows through the requested depth, retaining exhausted logits.
        logits, passes, _ = adaptive(
            model,
            b,
            5,
            Policy("conflict", 0, i + 1),
            t,
            lambda p: torch.ones(len(p), device=device, dtype=torch.bool),
            clock=lambda: 0.0,
        )
        if not (passes == i + 1).all():
            raise FloatingPointError("calibration depth was not reached")
        t[i] = fit_temperature(logits, b)
    b = requests(select, device)
    trials = []
    for signal in ("entropy", "margin", "conflict", "combined"):
        for threshold in (0.15, 0.35, 0.55, 0.75, 0.9):
            policy = Policy(signal, threshold)
            r, _ = audit(model, select, b, policy, t, torch.ones(3, device=device))
            trials.append((policy, r))

    # Empirical pilot ceiling, independent of production qualification.
    def value(r, cost):
        return (
            r["ready"] - cost * (r["passes"] - 1)
            if r["ready_risk"] is not None and r["ready_risk"] <= 0.05
            else -2
        )

    selected = []
    for cost in (0.0, 0.05):
        choice, r = max(trials, key=lambda item: value(item[1], cost))
        if value(r, cost) == -2:
            # No positive-coverage policy qualified. Keep one diagnostic
            # pass for Brier and pre-gate comparisons, withhold every answer.
            choice = Policy("conflict", 0, milliseconds=0)
        selected.append(choice)
    b = requests(post, device)
    fitted = []
    for policy in selected:
        logits, _, stopped = run(model, b, policy, t, offline=True)
        accepted = ~stopped.repeat_interleave(5)
        if accepted.any():
            subset = {k: b[k][accepted] for k in ("qtype", "target")}
            fitted.append(fit_temperature(logits[accepted], subset))
        else:
            fitted.append(torch.ones(3, device=device))
    return (
        t,
        selected,
        fitted,
        [(p.signal, p.threshold, r["passes"], r["ready"], r["ready_risk"]) for p, r in trials],
    )


def main():
    from .hybrid_bench import pilot_cases, pilot_metadata, timing_cases

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--variant", choices=["v2", "v4"], default="v4")
    parser.add_argument("--save")
    args = parser.parse_args()
    device = args.device
    train_cases, cal, test = pilot_cases()
    metadata = pilot_metadata(args.device, args.steps)
    batches = [batch(train_cases[i : i + 16], device) for i in range(0, len(train_cases), 16)]
    for seed in (17, 29, 41):
        torch.manual_seed(seed)
        model = Hybrid(tiny().to(device), args.variant, 2 if args.variant == "v2" else 1).to(device)
        if hasattr(model, "generator"):
            pretrain(model.generator.tokenizer, batches)
        train(model, batches.copy(), seed, args.steps, Weights())
        model.eval()
        t, policies, post, grid = calibrate(model, cal, device)
        if args.save:
            save_hybrid(model, f"{args.save}-{seed}.pt")
        b = requests(test, device)
        for policy, scale, cost in zip(policies, post, [0.0, 0.05], strict=True):
            r, hits = audit(model, test, b, policy, t, scale)
            ms, single_passes, single_stops = [], [], []
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for c in timing_cases(test):
                start = perf_counter()
                single = batch([c], device, 1)
                logits, count, stop = run(model, single, policy, t)
                p = outputs(logits / scale[single["qtype"]][:, None], single)
                if not stop.item():
                    assess(c, p[0])
                ms.append(1000 * (perf_counter() - start))
                single_passes.append(int(count.item()))
                single_stops.append(bool(stop.item()))
            r.update(
                ms=np.percentile(ms[5:], [50, 95]).tolist(),
                single_passes=float(np.mean(single_passes[5:])),
                single_abstained=sum(single_stops[5:]),
                single_requests=len(single_stops[5:]),
                parameters=sum(x.numel() for x in model.parameters()),
                frozen=sum(x.numel() for x in model.parameters() if not x.requires_grad),
                model_bytes=sum(x.numel() * x.element_size() for x in model.state_dict().values()),
                peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
            )
            print(
                json.dumps(
                    dict(
                        **metadata,
                        seed=seed,
                        cost=cost,
                        grid=grid,
                        policy=vars(policy),
                        temperatures=t.tolist(),
                        post=scale.tolist(),
                        report=r,
                        hits=hits.tolist(),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
