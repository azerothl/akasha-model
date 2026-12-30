"""Paired shared fits, with optional NCM TinyStories warm-up."""

import argparse
import json
import random
from pathlib import Path

import torch
from continuous_fit import SEEDS
from continuous_transfer import chunks
from ncm_sample import stories
from robust_fit import make
from route_fit import cache, prose_batch, read

from akasha_model.decision import DecisionModel, TinyEncoder, collate_items
from akasha_model.hybrid import tiny
from akasha_model.hybrid_bench import COLLATOR, SPLITS, fit_temperature, train
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.hybrid_codes import pretrain, semantic_key
from akasha_model.hybrid_loss import Weights
from akasha_model.robust import features
from akasha_model.shared import Shared

OUT = Path("runs/shared")


def story_batches(split, n):
    rng = random.Random(137)
    examples = stories(split, n)
    if n % 32 or len({w for _, w in examples}) < 4:
        raise ValueError("need complete batches and four distinct options")
    rows = []
    keys = []
    contexts = []
    batches = []
    for prompt, word in examples:
        menu = [word]
        while len(menu) < 4:
            other = rng.choice(examples)[1]
            if other not in menu:
                menu.append(other)
        rng.shuffle(menu)
        q = dict(type="choice", instructions="next", options=menu, label=menu.index(word))
        rows.append(COLLATOR.encode_question(prompt, q, list(range(4))))
        keys.append(torch.stack([semantic_key("choice", w) for w in menu]))
        contexts.append(features(prompt, bind=True))
        if len(rows) == 32:
            b = collate_items(rows, 0)
            b.update(
                keys=torch.stack(keys),
                features=torch.stack(contexts),
                links=torch.arange(32)[:, None],
            )
            batches.append({k: v.cuda() for k, v in b.items()})
            rows, keys, contexts = [], [], []
    return batches


def optimize(m, batches, steps, seed, story=False, fields=5):
    batches = batches.copy()
    rng = random.Random(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002 if story else 0.003)
    m.train()
    for i in range(steps):
        if i % len(batches) == 0:
            rng.shuffle(batches)
        b = batches[i % len(batches)]
        loss = m.loss(b, 1, 1) if story else m.loss(b, fields)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    m.eval()


@torch.no_grad()
def accuracy(m, batches):
    return torch.cat([m(b, 1)[0].argmax(1) == b["label"] for b in batches]).float().mean().item()


@torch.no_grad()
def predict(m, cal, held):
    def pad(x, v):
        return torch.nn.functional.pad(x, (0, 5 - x.size(1)), value=v)

    logits = torch.cat([pad(m(b)[0], -1e4) for b in cal])
    cb = dict(
        target=torch.cat([pad(b["target"], 0.0) for b in cal]),
        qtype=torch.cat([b["qtype"] for b in cal]),
    )
    m.set_temperature(fit_temperature(logits, cb))
    results = []
    for b in held:
        x = {k: v for k, v in b.items() if k not in ("label", "target")}
        scores, a, r = m(x)
        results.append(
            (
                pad(scores.softmax(-1), 0).reshape(-1, 5, 5),
                a.flatten(),
                r.flatten(),
                b["label"].reshape(-1, 5),
                pad(b["target"], 0).reshape(-1, 5, 5),
            )
        )
    return {
        k: torch.cat(col).cpu()
        for k, col in zip(
            ("p", "arm", "risk", "label", "target"), zip(*results, strict=True), strict=True
        )
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    warm = story_batches("train", 2048)
    valid = story_batches("valid", 256)
    if args.official:
        fit, cal, route, test = read(args.official)
        training = chunks(fit, 4, 2)
        calibration = chunks(cal, 8, 1)
        held = chunks(route, 8, 1) + chunks(test, 8, 1)
        states = [r["context"] for r in fit]
    else:
        cases = [dossier(i) for i in SPLITS["train"]]
        states = [c.state for c in cases]
        training = [
            prose_batch(cases[i : i + 16], v) if v % 2 else make(cases[i : i + 16], v, True, True)
            for v in range(10)
            for i in range(0, len(cases), 16)
        ]
        cal = make([dossier(i) for i in SPLITS["cal"]], bind=True)
    for seed in SEEDS:
        for name in ("v0", "shared", "ncm") if args.official else ("shared", "ncm"):
            torch.manual_seed(seed)
            m = (
                DecisionModel(
                    TinyEncoder(hidden_size=32, layers=1, max_len=384, dropout=0.0),
                    head_layers=0,
                    option_pooling="marker_span_mean",
                )
                if args.official
                else tiny()
            )
            m = m.cuda()
            score = None
            if name == "v0":
                train(m, training.copy(), seed, 3 * len(training), Weights(coherence=0))
                result = cache(m, calibration, held)
            else:
                m = Shared(m).cuda()
                m.residual.fit_prior(states, bind=True)
                pretrain(m.generator.tokenizer, training, len(training) if args.official else 160)
                if name == "ncm":
                    optimize(m, warm, len(warm), seed, True)
                score = accuracy(m.eval(), valid)
                torch.manual_seed(seed + 1)
                optimize(m, training, 3 * len(training) if args.official else 160, seed)
                if args.official:
                    result = predict(m, calibration, held)
                else:
                    with torch.no_grad():
                        m.set_temperature(fit_temperature(m(cal, 5, 2)[0], cal))
                    result = m.state_dict()
            torch.save(result, OUT / f"{'official-v2-' if args.official else ''}{name}-{seed}.pt")
            print(json.dumps(dict(seed=seed, arm=name, tiny_valid=score)), flush=True)


if __name__ == "__main__":
    main()
