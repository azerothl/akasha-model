"""Offline official-test diagnostics. Only reconstruction uses target labels."""

import argparse
import json
from pathlib import Path

import torch
from concept_warm import ROOT
from scale_fit import SEEDS, SIZES, base, chunks, read

from akasha_model.concept import Concept


@torch.inference_mode()
def measure(m, b):
    inputs = {k: v for k, v in b.items() if k not in ("label", "target")}
    x, c = m.encode_context(inputs)
    scores, pred = m.concept_logits(inputs, x, c, 1)
    g = m.generator
    z = g.latent(pred[0], 0) + g.latent(pred[1], 1)
    bias = g.tokenizer.decode(z, inputs).masked_fill(~b["marker_mask"], 0)
    plain = scores - 0.2 * bias / m.base.temperature[b["qtype"]][:, None]
    _, labels, reconstruction = g.tokenizer(b)
    hits = [(logits.argmax(-1) == b["label"]).reshape(-1, 5) for logits in [scores, plain]]
    cols = [h.all(1) for h in hits] + [h.float().mean(1) for h in hits]
    for target, generated, recon in zip(labels, pred, reconstruction, strict=True):
        cols.extend(
            [
                (target == generated.argmax(-1)).reshape(-1, 5).float().mean(1),
                (recon.argmax(-1) == b["label"]).reshape(-1, 5).float().mean(1),
            ]
        )
    return torch.stack(cols, 1), torch.stack([*labels, *(p.argmax(-1) for p in pred)], 1)


def main(folder):
    batches = chunks(read(folder)[-1], 8, 1)
    for seed in SEEDS:
        for size in SIZES:
            m = Concept(base()).cuda().eval()
            m.load_state_dict(
                torch.load(ROOT / f"model-{size}-{seed}.pt", weights_only=True, map_location="cuda")
            )
            rows, codes = zip(*(measure(m, b) for b in batches), strict=True)
            values = torch.cat(rows).mean(0).tolist()
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        size=size,
                        complete=values[:2],
                        field=values[2:4],
                        coarse=values[4:6],
                        fine=values[6:8],
                        used=[x.unique().numel() for x in torch.cat(codes).T],
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path, required=True)
    main(parser.parse_args().official)
