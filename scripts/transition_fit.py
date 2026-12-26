"""Fit single-pass transition heads on frozen training evidence."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, attach, chunks, components, decoders, inputs, partitions
from episode_audit import restore
from episode_data import OUT, load
from episode_fit import frozen

from akasha_model.episode import concept_scores
from akasha_model.latent_joint import evidence, joint
from akasha_model.transition import Transition, objective, splice

DEST = Path("runs/transition")


def official_inputs(state, d, w):
    p, z, c = state
    return torch.cat((p, z, c[:, None].expand(-1, 5, -1)), 2), d.scores(p) + w * d.bias


def factor_inputs(head, state, ids):
    net, factor, d, w = head
    feat, delta, a = frozen(state, net, ids)
    logits, h = factor(*feat)
    base = joint(d, state["p"], delta, w + a)[0]
    features = torch.cat((h, logits.softmax(-1)), 2)
    op, limits, effects = features.unbind(1)
    return (
        torch.stack((op, effects, limits, effects, limits), 1),
        0.5 * (base + concept_scores(logits, d.options)),
        feat[0],
        h,
    )


def fit(seed, x, prior, y, options, mix=False):
    torch.manual_seed(seed)
    model = Transition(x.size(-1)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
    for _ in range(160):
        idx = torch.randint(len(y), (100,), device=x.device)
        a, b, p = x[idx], y[idx], prior[idx]
        if mix:
            u, v = splice(a[:32], b[:32])
            # No original tuple prior for artificial recombinations.
            a, b, p = (
                torch.cat((u, a[32:])),
                torch.cat((v, b[32:])),
                torch.cat((torch.zeros_like(p[:32]), p[32:])),
            )
        loss = objective(model(a, p, options), b, options)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def restore_step(path):
    weights = load(path)
    model = Transition(len(weights["encode.0.weight"])).cuda()
    model.load_state_dict(weights)
    return model.eval()


def main(folder):
    DEST.mkdir(parents=True, exist_ok=True)
    train = partitions(folder)["train"]
    meta = load(OUT / "meta.pt")["train"]
    for seed in SEEDS:
        _, m, _, old, _ = components(seed)
        for task, d in decoders(train).items():
            rows = [r for r in train if r["workflow"] == task]
            with torch.no_grad():
                mats = [evidence(m, inputs(b)) for b in attach(chunks(rows, 8, 1), rows, 8, 1)]
                x, p = official_inputs(
                    tuple(torch.cat(t) for t in zip(*mats, strict=True)), d, old["weight"]
                )
            y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows], device="cuda")
            torch.save(fit(seed, x, p, y, d.options).state_dict(), DEST / f"{task}-{seed}.pt")
        head = restore(seed, -1)
        with torch.no_grad():
            x, p, _, _ = factor_inputs(head, load(OUT / f"states-{seed}.pt")["train"], meta["ids"])
        for mix in (False, True):
            model = fit(seed, x, p, meta["labels"], head[2].options, mix)
            torch.save(model.state_dict(), DEST / f"step-{seed}-{mix}.pt")
        print(seed, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
