"""Train two-stage span concepts, transferring only the prefix encoder."""

from pathlib import Path

import torch
from scale_warm import ROOT as DATA
from scale_warm import SEEDS, base, indices
from torch.nn import functional as F

from akasha_model.span_codes import SpanGenerator, SpanTokenizer

ROOT = Path("runs/concept")


def spans(ids):
    # The layout ends with 64 ASCII bytes then SEP. Exclude every menu byte.
    return ids[:, -65:-17].long(), ids[:, -17:-1].long()


def update(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    data, _ = torch.load(DATA / "choices.pt", map_location="cuda", weights_only=True)
    prefix, target = spans(data["input_ids"])
    for size in (20000, 100000):
        for seed in SEEDS:
            torch.manual_seed(seed)
            encoder = base().encoder.cuda()
            vq = SpanTokenizer().cuda()
            opt = torch.optim.AdamW(vq.parameters(), lr=0.004, fused=True)
            for idx in indices(size, seed).cuda():
                update(opt, vq(target[idx])[0])
            m = SpanGenerator(encoder, vq).cuda()
            with torch.no_grad():
                codes = [[], [], []]
                hits = []
                for chunk in target[:size].split(1000):
                    _, labels, logits = vq(chunk)
                    hits.append((logits.argmax(-1) == chunk).float().mean())
                    for buf, x in zip(codes, labels, strict=True):
                        buf.append(x)
                codes = [torch.cat(group) for group in codes]
            opt = torch.optim.AdamW(m.parameters(), lr=0.001, fused=True)
            for idx in indices(size, seed + 100).cuda():
                outputs, _ = m(prefix[idx])
                loss = sum(
                    F.cross_entropy(out.flatten(0, 1), y[idx].flatten())
                    for out, y in zip(outputs, codes, strict=True)
                )
                update(opt, loss)
            torch.save(encoder.state_dict(), ROOT / f"span-{size}-{seed}.pt")
            print(
                size,
                seed,
                torch.stack(hits).mean().item(),
                [c.unique().numel() for c in codes],
                loss.item(),
                flush=True,
            )


if __name__ == "__main__":
    main()
