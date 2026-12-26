"""Frozen NCM encoders with outcome-trained soft feedback. One prefix per XES case."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, decoders, partitions
from align_fit import Candidate
from blend_cases import cohort
from bridge_transfer import candidate
from coadapt_events import cases
from foresight_data import PAYMENTS
from foresight_data import ROOT as FORESIGHT
from scaleup_transfer import DIGEST
from scaleup_transfer import ROOT as SCALE
from semantic_data import embed
from stream_data import FILES, traces
from stream_transfer import travel_cuts
from torch.nn import functional as F

from akasha_model.history_fusion import trigrams
from akasha_model.risk_bound import certificate, upper

DEPTHS = ("history", "latent", "feedback", "adaptive")
# Four processes and two additional transfer probes, two frozen encoders, three seeds.
FAMILY = 6 * 2 * len(SEEDS) * len(DEPTHS)


def sources():
    yield "loans", traces("loans")
    yield "payments", cases(FORESIGHT / "payments.xes.gz", PAYMENTS)
    yield "domestic", cases(SCALE / "domestic.xes.gz", DIGEST)
    yield "travel", cases(*FILES["travel"])


@torch.no_grad()
def branches(model, ids, bank, keys):
    enc = model.net.encoder
    seq = enc(ids)
    latent = model.horizons(seq)
    codes = enc(keys)
    nxt = [latent[:, 0]]
    rolling = seq
    for _ in range(2):
        top = (nxt[-1] @ bank.T).argmax(1)
        rolling = torch.cat([rolling[:, 1:], codes[top, None]], 1)
        nxt.append(model.net.first(rolling))
    feedback = torch.stack(nxt, 1)

    def summary(v):
        return F.normalize(v[:, 0] + 0.5 * v[:, 1] + 0.25 * v[:, 2], dim=1)

    p = torch.stack([latent, feedback], 2) @ bank.T
    vals, idx = (p / 0.08).softmax(-1).topk(2)
    meta = torch.cat(
        [
            vals[..., 0].flatten(1),
            (vals[..., 0] - vals[..., 1]).flatten(1),
            (idx[:, :, 0, 0] == idx[:, :, 1, 0]).float(),
            torch.ones_like(vals[:, 0, 0, :1]),
        ],
        1,
    )
    return seq.flatten(1), summary(latent), summary(feedback), meta


def train(name, inputs, inverse, parts, truth):
    context, a, b, meta = inputs
    ix = parts[0]
    counts = torch.zeros(len(a), 32, device=a.device)
    counts.index_add_(0, inverse[ix], F.one_hot(truth[ix], 32).float())
    w = context.new_zeros(context.size(1) + a.size(1) + 1, 32, requires_grad=True)
    gate = context.new_zeros(meta.size(1), 1, requires_grad=True)
    opt = torch.optim.Adam([w, gate], lr=0.075)

    def decision():
        if name == "adaptive":
            z = a + (meta @ gate).sigmoid() * (b - a)
        elif name == "latent":
            z = a
        elif name == "feedback":
            z = b
        else:
            z = torch.zeros_like(a)
        return torch.cat([context, z, meta[:, -1:]], 1) @ w

    for _ in range(180):
        opt.zero_grad()
        loss = (
            -(counts * decision().log_softmax(1)).sum()
            + 0.3 * w[:-1].square().sum()
            + 0.5 * gate.square().sum()
        )
        loss.backward()
        opt.step()
    logits = decision().detach()[inverse]
    weight = (meta @ gate.detach()).sigmoid()[inverse[parts[-1]]]
    return logits, float(weight.mean()) if name == "adaptive" else None


@torch.no_grad()
def evaluate(logits, truth, parts, options, *, family=FAMILY, **info):
    """Report risk and calibration on fresh splits. No model selection by test outcome."""
    assert torch.isfinite(logits).all()
    _, cal, risk, test = parts
    temps = logits.new_tensor([0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0])
    z = logits[cal][None] / temps[:, None, None]
    nll = -z.log_softmax(2).gather(2, truth[cal][None, :, None].expand(len(temps), -1, 1))
    temp = temps[nll.mean((1, 2)).argmin()]
    score, pred = (logits / temp).softmax(1).max(1)
    wrong = pred != truth
    cut, bounds = certificate(
        score[risk].cpu().numpy(),
        wrong[risk].cpu().numpy(),
        (0.50, 0.75, 0.90, 0.95, 0.975, 0.99),
        alpha=0.05 / family,
    )
    take = score[test] >= cut
    correct = options[pred[test]] == options[truth[test]]

    def brier(idx):
        return float((score[idx] - (~wrong[idx]).float()).square().mean())

    print(
        json.dumps(
            dict(
                **info,
                n=list(map(len, parts)),
                temp=float(temp),
                exact=int(correct.all(1).sum()),
                fields=correct.sum(0).tolist(),
                brier=brier(test),
                risk_brier=brier(risk),
                early=brier(test[: len(test) // 2]),
                late=brier(test[len(test) // 2 :]),
                cut=cut,
                best=min(v[-1] for v in bounds),
                accepted=int(take.sum()),
                accepted_nonzero=int((take & (truth[test] != 0)).sum()),
                predicted_nonzero=int((take & (pred[test] != 0)).sum()),
                nonzero=int((truth[test] != 0).sum()),
                errors=int((take & wrong[test]).sum()),
                later_bound=upper(int((take & wrong[test]).sum()), int(take.sum()), 0.05),
            )
        ),
        flush=True,
    )


def parents(ds, seed):
    yield "compact", Candidate(seed, "small_map", ds).model
    yield "344k", candidate(seed, "large", ds).model


def main(folder):
    ds = decoders(partitions(folder)["train"])
    options = (torch.arange(32, device="cuda")[:, None] >> torch.arange(5, device="cuda")) & 1
    for source, events in sources():
        rows, targets = cohort(source, events, travel_cuts())
        unique = sorted({x for _, _, x, _ in rows})
        lookup = {v: i for i, v in enumerate(unique)}
        inverse = torch.tensor([lookup[x] for _, _, x, _ in rows], device="cuda")
        truth = torch.tensor([y for _, _, _, y in rows], device="cuda")
        parts = [
            torch.tensor([i for i, (_, g, _, _) in enumerate(rows) if g == j], device="cuda")
            for j in range(4)
        ]
        assert all(len(p) > 0 for p in parts) and len(targets) >= 2
        ids = torch.tensor([[trigrams(t, 64) for t in x] for x in unique], device="cuda")
        keys = torch.tensor([trigrams(t, 64) for t in targets], device="cuda")
        with torch.no_grad():
            vectors = embed(targets)
            z = torch.stack([vectors[t] for t in targets])
            bank = F.normalize(z - z.mean(0), dim=-1)
        for seed in SEEDS:
            for base, model in parents(ds, seed):
                data = branches(model, ids, bank, keys)
                for name in DEPTHS:
                    logits, weight = train(name, data, inverse, parts, truth)
                    evaluate(
                        logits,
                        truth,
                        parts,
                        options,
                        source=source,
                        arm=name,
                        parent=base,
                        seed=seed,
                        unique=len(inverse[parts[-1]].unique()),
                        bank=len(targets),
                        feedback=weight,
                    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
