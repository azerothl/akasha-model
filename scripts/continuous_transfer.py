"""Independent paired training on local, untouched typed-decisions splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from continuous_fit import SEEDS

from akasha_model.decision import ByteTokenizer, DecisionModel, MaskCollator, TinyEncoder
from akasha_model.hybrid import Hybrid, links
from akasha_model.hybrid_bench import canonical, fit_temperature, paired, predict, train
from akasha_model.hybrid_codes import pretrain, semantic_key
from akasha_model.hybrid_loss import Weights
from akasha_model.multitask import validate_multi
from akasha_model.robust import features
from akasha_model.selective import calibrate, confidence


def encode(rows, views):
    examples = [validate_multi(row) for row in rows]
    collator = MaskCollator(
        ByteTokenizer(), max_len=384, head_max_len=192, group_size=views, seed=59
    )
    b = collator(examples)
    keys = torch.zeros(len(rows) * 5, 5, 16)
    scopes = []
    for i, row in enumerate(rows):
        names = [q["id"] for q in row["questions"]]
        assert len(names) == 5
        scopes.append((names, [names]))
        for j, q in enumerate(row["questions"]):
            values = q.get("options", q.get("levels", ["false", "true"]))
            for k, v in enumerate(values):
                keys[5 * i + j, k] = semantic_key(
                    q["type"], v["name"] if isinstance(v, dict) else v
                )
    b["features"] = torch.stack([features(row["context"]) for row in rows]).repeat_interleave(
        5 * views, 0
    )
    b["links"] = links(scopes, views)
    b["keys"] = keys[torch.arange(len(keys) * views)[:, None] // views, b["option_order"]]
    return {k: v.cuda() for k, v in b.items()}


def chunks(rows, size, views):
    return [encode(rows[i : i + size], views) for i in range(0, len(rows), size)]


@torch.no_grad()
def evaluate(model, cal, test, workflows):
    model.eval()

    def pad(x, value):
        return torch.nn.functional.pad(x, (0, 5 - x.size(1)), value=value)

    logits = torch.cat([pad(predict(model, b), -1e4) for b in cal])
    cb = dict(
        target=torch.cat([pad(b["target"], 0.0) for b in cal]),
        qtype=torch.cat([b["qtype"] for b in cal]),
    )
    model.set_temperature(fit_temperature(logits, cb))
    threshold = calibrate(
        torch.cat(
            [
                confidence(predict(model, b).softmax(-1).reshape(-1, 5, b["target"].size(1)))
                for b in cal
            ]
        )
    )
    accepted = []
    hits = []
    briers = []
    for b in test:
        x = {k: v for k, v in b.items() if k not in ("target", "label")}
        p = canonical(predict(model, x).softmax(-1), x)
        accepted.append((confidence(p.reshape(-1, 5, p.size(1))) >= threshold).cpu())
        hits.append((p.argmax(-1) == b["label"]).reshape(-1, 5).cpu())
        briers.append((p - b["target"]).square().sum(-1).cpu())
    h = torch.cat(hits).numpy()
    keep = torch.cat(accepted).numpy()
    return dict(
        threshold=threshold,
        accepted=int(keep.sum()),
        kept_exact=int(h[keep].all(1).sum()),
        exact=h.all(1).mean(),
        field=h.mean(),
        brier=torch.cat(briers).mean().item(),
        workflow={w: h[workflows == w].mean() for w in set(workflows)},
    ), h.all(1).astype(float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--robust", action="store_true")
    parser.add_argument("--filtered", action="store_true")
    args = parser.parse_args()
    folder = args.folder

    def read(split):
        return list(
            map(json.loads, (folder / f"{split}.jsonl").read_text(encoding="utf-8").splitlines())
        )

    rows, held = read("train"), read("test")
    assert len(rows) == 1200 and len(held) == 400
    assert not {r["id"] for r in rows}.intersection(r["id"] for r in held)
    training = chunks([r for i, r in enumerate(rows) if i % 6], 4, 2)
    cal = chunks(rows[::6], 8, 1)
    test = chunks(held, 8, 1)
    workflows = np.array([r["workflow"] for r in held])
    other = "filtered" if args.filtered else "robust" if args.robust else "v1"
    control = "robust" if args.filtered else "continuous"
    diffs = {control: [], other: []}
    for seed in SEEDS:
        for name in ("v0", control, other):
            torch.manual_seed(seed)
            m = DecisionModel(
                TinyEncoder(hidden_size=32, layers=1, max_len=384, dropout=0.0),
                head_layers=0,
                option_pooling="marker_span_mean",
            ).cuda()
            if name != "v0":
                m = Hybrid(m, name).cuda()
            if name == "filtered":
                m.residual.fit_prior(row["context"] for i, row in enumerate(rows) if i % 6)
            if name in ("continuous", "robust", "filtered"):
                pretrain(m.generator.tokenizer, training, len(training))
            train(m, training.copy(), seed, len(training) * args.epochs, Weights(coherence=0))
            result, hits = evaluate(m, cal, test, workflows)
            if name == "v0":
                ref = hits
            else:
                diffs[name].append(hits - ref)
            print(json.dumps(dict(seed=seed, arm=name, **result)), flush=True)
    for name in diffs:
        print(json.dumps(dict(arm=name, paired=paired(np.mean(diffs[name], 0)))), flush=True)
    comparison = other if other != "v1" else "linked"
    delta = np.mean(diffs[control], 0) - np.mean(diffs[other], 0)
    print(json.dumps({f"{control}_minus_{comparison}": paired(delta)}), flush=True)


if __name__ == "__main__":
    main()
