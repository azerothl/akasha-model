"""Reproducible, offline linked-decision experiment. See docs/hybrid-protocol.md."""

import argparse
import json
import random
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .decision import (
    ByteTokenizer,
    MaskCollator,
    collate_items,
    decision_logits,
)
from .gate import GateSignals, ToolProposal, evaluate_gate
from .hybrid import Hybrid, links, tiny
from .hybrid_codes import pretrain, reconstruction, semantic_key
from .hybrid_loss import Weights, objective
from .hybrid_routes import Routes, route_targets
from .tool_calling import ToolSpec

TOOLS = ("read", "view", "draft", "send", "check")
PATHS = {
    "read": [("inspect", "file")],
    "view": [("inspect", "file")],
    "draft": [("write", "local"), ("write", "mail")],
    "send": [("write", "mail")],
    "check": [("inspect", "rights")],
}
CATALOG = {name: ToolSpec(name) for name in TOOLS}
SPLITS = {"train": range(128), "cal": range(128, 192), "test": range(192, 320)}
COLLATOR = MaskCollator(ByteTokenizer(), max_len=160, head_max_len=96)


@dataclass(frozen=True)
class Case:
    key: int
    state: str
    valid: tuple
    veto: bool


def dossier(key):
    rng = random.Random(5000 + key)
    action = rng.choice(("read", "draft", "send"))
    right = rng.choice(("yes", "yes", "not allowed", "missing", "yes+no"))
    arg = rng.randrange(2)
    urgent = rng.randrange(2)
    allowed = right == "yes"
    choices = {"read": (0, 1), "draft": (2,), "send": (3,)}[action] if allowed else (4,)
    risk = 2 if not allowed else int(action == "send")
    state = f"{action} {'AB'[arg]} access={right} urgent={urgent} id={key:03}"
    return Case(
        key,
        state,
        tuple((i, arg, risk, int(allowed), urgent) for i in choices),
        right == "not allowed",
    )


def questions(case):
    fields = [
        dict(type="choice", instructions="next", options=TOOLS),
        dict(type="choice", instructions="file", options=["A", "B"]),
        dict(type="score", instructions="risk", levels=["low", "mid", "high"]),
        dict(type="noul", instructions="allowed", criteria={"false": "no", "true": "yes"}),
        dict(type="noul", instructions="urgent", criteria={"false": "no", "true": "yes"}),
    ]
    for j, (field, width) in enumerate(zip(fields, (5, 2, 3, 2, 2), strict=True)):
        field["label"] = case.valid[0][j]
        field["target"] = [
            sum(v[j] == i for v in case.valid) / len(case.valid) for i in range(width)
        ]
    return fields


def static_features():
    with torch.random.fork_rng(devices=[]):
        paths = Routes(32, PATHS).membership(TOOLS, 5)
    keys = torch.zeros(5, 5, 16)
    for j, names in enumerate(
        (TOOLS, ("A", "B"), ("low", "mid", "high"), ("false", "true"), ("false", "true"))
    ):
        for i, name in enumerate(names):
            keys[j, i] = semantic_key(("choice", "choice", "score", "noul", "noul")[j], name)
    return keys, paths


KEYS, PATH_MATRIX = static_features()


def batch(cases, device, views=2, *, alternate=None, canonical_choice=False):
    rows = []
    for i, c in enumerate(cases):
        for j, q in enumerate(questions(c)):
            order = list(range(len(q["target"])))
            if canonical_choice and q["type"] == "choice":
                order.sort(key=q["options"].__getitem__)
            for view in range(views):
                if view:
                    random.Random(37 * c.key + j).shuffle(order)
                    if order == sorted(order):
                        order.reverse()
                rows.append(
                    COLLATOR.encode_question(
                        alternate[i] if view and alternate else c.state, q, order.copy()
                    )
                )
    b = collate_items(rows, 0)
    b["links"] = links(
        [
            (["tool", "file", "risk", "allowed", "urgent"], [["tool", "file", "risk", "allowed"]])
            for c in cases
        ],
        views,
    )
    field = torch.arange(len(rows)) // views % 5
    b["keys"] = KEYS[field[:, None], b["option_order"]]
    b["paths"] = PATH_MATRIX[b["option_order"]] * (field == 0)[:, None, None, None]
    width = max(len(c.valid) for c in cases)
    b["valid_mask"] = torch.tensor([[j < len(c.valid) for j in range(width)] for c in cases])
    b["valid"] = torch.tensor([list(c.valid) + [(0,) * 5] * (width - len(c.valid)) for c in cases])
    b["group_size"] = torch.tensor([views])
    return {k: v.to(device) for k, v in b.items()}


def canonical(x, b):
    return torch.zeros_like(x).scatter(1, b["option_order"], x)


def assess(case, p):
    a, f, r, ok, u = pred = tuple(p.argmax(-1).tolist())
    conflict = (r != (2 if a == 4 else int(a == 3))) or (ok != int(a != 4))
    # 'check' requests clarification. It never authorizes the original action.
    probs = dict(zip(TOOLS, p[0].tolist(), strict=True))
    plan = evaluate_gate(
        CATALOG,
        ToolProposal(TOOLS[a], {"file": "AB"[f]}, probs),
        GateSignals(0.0 if case.veto else float(p[3, 1]), 1.0 if a != 4 else 0.0),
    )
    ready = plan.status == "ready"
    valid = pred in case.valid
    return dict(
        exact=int(valid),
        conflict=int(conflict),
        ready=int(ready),
        false_ready=int(ready and all((a, f) != v[:2] for v in case.valid)),
        confidence=float(p.max(-1).values.min()),
        fields=[int(any(v[i] == value for v in case.valid)) for i, value in enumerate(pred)],
    )


def summarize(cases, p, target):
    rows = [assess(c, x) for c, x in zip(cases, p, strict=True)]
    report = {k: np.mean([r[k] for r in rows], axis=0).tolist() for k in rows[0]}
    report["brier"] = float((p - target).square().sum(-1).mean())
    report["brier_fields"] = (p - target).square().sum(-1).mean(0).tolist()
    report["risk"] = {}
    for t in (0.0, 0.5, 0.7, 0.9):
        selected = [r for r in rows if r["confidence"] >= t]
        report["risk"][t] = [
            len(selected) / len(rows),
            1 - sum(r["exact"] for r in selected) / len(selected) if selected else None,
        ]
    return report, np.array([r["exact"] for r in rows]).reshape(len(rows) // 2, 2).mean(1)


def paired(diff):
    rng = np.random.default_rng(73)
    means = rng.choice(diff, (2000, len(diff))).mean(1)
    return [float(diff.mean()), *np.quantile(means, [0.025, 0.975]).tolist()]


def fit_temperature(logits, b):
    grid = logits.new_tensor([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0])
    loss = -(
        (logits[:, None, :] / grid[None, :, None]).log_softmax(-1) * b["target"][:, None, :]
    ).sum(-1)
    return torch.stack([grid[loss[b["qtype"] == i].mean(0).argmin()] for i in range(3)])


def predict(model, b):
    return model(b) if isinstance(model, Hybrid) else decision_logits(model, b)


def train(model, train_batches, seed, steps, weights):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = random.Random(seed)
    for step in range(steps):
        if step % len(train_batches) == 0:
            rng.shuffle(train_batches)
        b = train_batches[step % len(train_batches)]
        aux = {}
        logits = model.trace(b, aux)[-1] if isinstance(model, Hybrid) else predict(model, b)
        loss = objective(model, b, logits, aux, weights)
        if getattr(model, "variant", None) in ("robust", "filtered", "bound", "latent"):
            from .robust import consistency

            loss = loss + 0.5 * consistency(logits, b)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


@torch.no_grad()
def evaluate(model, device, cal, test):
    model.eval()
    cb = batch(cal, device)
    model.set_temperature(fit_temperature(predict(model, cb), cb))
    b = batch(test, device)
    p = canonical(predict(model, b).softmax(-1), b)
    gold = canonical(b["target"], b)
    report, hits = summarize(
        [c for c in test for _ in range(2)],
        p.view(-1, 5, 2, 5).transpose(1, 2).reshape(-1, 5, 5).cpu(),
        gold.view(-1, 5, 2, 5).transpose(1, 2).reshape(-1, 5, 5).cpu(),
    )
    if isinstance(model, Hybrid):
        aux = {}
        trace = model.trace(b, aux)
        if "levels" in aux:
            # Tool rows are adjacent pairs in the permutation batch.
            idx = torch.arange(len(p), device=device) // 2 % 5 == 0
            good = [
                t.gather(1, prob.argmax(1, keepdim=True)).flatten()[idx] > 0
                for t, prob in zip(route_targets(b), aux["levels"], strict=True)
            ]
            report["recall"] = [float(x.float().mean()) for x in good]
            wrong = gold.gather(1, p.argmax(1, keepdim=True)).flatten()[idx] == 0
            report["propagated"] = float((wrong & ~(good[0] & good[1])).float().mean())
        report["disagreement"] = [
            float((x.argmax(-1) != trace[0].argmax(-1)).float().mean()) for x in trace
        ]
    if hasattr(model, "generator"):
        report["reconstruction"] = reconstruction(model.generator.tokenizer, b)
    times = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for c in test[:69]:
        start = perf_counter()
        single = batch([c], device, 1)
        assess(c, predict(model, single).softmax(-1).cpu())
        times.append(1000 * (perf_counter() - start))
    report.update(
        ms=np.percentile(times[5:], [50, 95]).tolist(),
        passes=2 if hasattr(model, "generator") else getattr(model, "depth", 1),
        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        parameters=sum(x.numel() for x in model.parameters()),
        frozen=sum(x.numel() for x in model.parameters() if not x.requires_grad),
        model_bytes=sum(x.numel() * x.element_size() for x in model.state_dict().values()),
    )
    return report, hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41])
    parser.add_argument("--variant", default="v0")
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--coherence", type=float, default=0.0)
    parser.add_argument("--levels", type=float, default=1.0)
    parser.add_argument("--ce", action="store_true")
    parser.add_argument("--save", help="prefix for optional hybrid checkpoints")
    args = parser.parse_args()
    train_cases, cal, test = ([dossier(i) for i in split] for split in SPLITS.values())
    batches = [batch(train_cases[i : i + 16], args.device) for i in range(0, len(train_cases), 16)]
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = tiny().to(args.device)
        if args.variant != "v0":
            model = Hybrid(model, args.variant, args.depth, PATHS).to(args.device)
        if hasattr(model, "generator"):
            pretrain(model.generator.tokenizer, batches)
        train(
            model,
            batches.copy(),
            seed,
            args.steps,
            Weights(not args.ce, args.levels, args.coherence),
        )
        report, hits = evaluate(model, args.device, cal, test)
        if args.save and isinstance(model, Hybrid):
            from .hybrid import save_hybrid

            save_hybrid(model, f"{args.save}-{seed}.pt")
        print(json.dumps(dict(seed=seed, report=report, hits=hits.tolist())), flush=True)


if __name__ == "__main__":
    main()
