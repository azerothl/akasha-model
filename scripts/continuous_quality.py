"""Paired quality audit on two disjoint synthetic cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from continuous_fit import ARMS, SEEDS

from akasha_model.hybrid import load_hybrid, tiny
from akasha_model.hybrid_bench import TOOLS, batch, canonical, paired, predict, summarize
from akasha_model.hybrid_bench import legacy_dossier as dossier


def load(folder, name, seed, device):
    path = folder / f"{name}-{seed}.pt"
    m = tiny()
    if name in ("v0", "joint"):
        m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    else:
        m = load_hybrid(path, m)
    return m.to(device).eval()


@torch.inference_mode()
def quality(model, cases, device, sorted_choice=False):
    probs = []
    targets = []
    for i in range(0, len(cases), 32):
        chunk = cases[i : i + 32]
        b = batch(chunk, device)
        if sorted_choice:
            # Exercise the local API's canonical Choice ordering on the tool field.
            from akasha_model.hybrid_bench import COLLATOR, KEYS, questions

            order = sorted(range(len(TOOLS)), key=TOOLS.__getitem__)
            for j, c in enumerate(chunk):
                item = COLLATOR.encode_question(c.state, questions(c)[0], order)
                k = 10 * j
                for field, key in (
                    ("input_ids", "ids"),
                    ("marker_pos", "markers"),
                    ("option_ends", "option_ends"),
                    ("option_order", "order"),
                    ("target", "target"),
                ):
                    b[field][k, : len(item[key])] = torch.tensor(item[key], device=device)
                b["keys"][k] = KEYS[0, order].to(device)
        gold = canonical(b["target"], b)
        for key in ("valid", "valid_mask", "label", "target"):
            del b[key]
        p = canonical(predict(model, b).softmax(-1), b)
        for x, out in ((p, probs), (gold, targets)):
            out.append(x.view(-1, 5, 2, 5).transpose(1, 2).cpu())
    p, t = torch.cat(probs), torch.cat(targets)
    if sorted_choice:
        p = p[:, 0:1].expand_as(p)
        t = t[:, 0:1].expand_as(t)
    report, hits = summarize(
        [c for c in cases for _ in range(2)], p.reshape(-1, 5, 5), t.reshape(-1, 5, 5)
    )
    return report, hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("runs/continuous"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for start, end, api in ((192, 320, False), (320, 832, False), (320, 832, True)):
        cases = [dossier(i) for i in range(start, end)]
        n = len(cases) * (1 if api else 2)
        for name in ARMS:
            records = [
                quality(load(args.folder, name, s, args.device), cases, args.device, api)
                for s in SEEDS
            ]
            reports, hits = zip(*records, strict=True)
            exact = np.mean(hits, 0)
            if name == "v0":
                base = exact
            result = {
                k: float(np.mean([r[k] for r in reports]))
                for k in ("exact", "brier", "conflict", "ready")
            }
            result.update(
                cohort=start,
                api=api,
                arm=name,
                paired=paired(exact - base),
                false=[round(n * r["false_ready"]) for r in reports],
                ready_counts=[round(n * r["ready"]) for r in reports],
                by_seed=[r["exact"] for r in reports],
            )
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
