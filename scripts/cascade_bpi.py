"""BPI 2012. Forecast two completed activities in the next 48 hours per trace."""

import json
import sys
from collections import Counter
from pathlib import Path

import torch
from adaptive_official import SEEDS
from cascade_data import END, example, traces
from cascade_fit import ROOT, restore_student
from delta_fit import student
from episode_audit import logistic
from latent_fit import OUT, load
from scale_warm import base
from semantic_data import embed
from torch import nn
from torch.nn import functional as F

from akasha_model.cascade_gate import Gate
from akasha_model.decision import ByteTokenizer
from akasha_model.history_fusion import trigrams
from akasha_model.risk_bound import certificate, upper


def load_data(path):
    rows = [r for trace in traces(path) if (r := example(trace)) is not None]
    return encode_rows(rows)


def encode_rows(rows):
    pairs = sorted({r[-1] for r in rows if r[0] == 0})
    labels = {v: i for i, v in enumerate(pairs)}
    phrases = sorted({p for r in rows for p in r[1]})
    lookup = {p: i for i, p in enumerate(phrases)}

    def tensor(x):
        return torch.tensor(x, device="cuda")

    data = []
    for s in range(4):
        split = [r for r in rows if r[0] == s]
        data.append(
            (
                tensor([[lookup[p] for p in r[1]] for r in split]),
                tensor([r[2] for r in split]),
                tensor([labels.get(r[-1], -1) for r in split]),
            )
        )
    # Training-only conditional event frequency with global backoff.
    freq = Counter((r[3], r[-1]) for r in rows if r[0] == 0)
    prior = Counter(r[-1] for r in rows if r[0] == 0)

    def distribution(last):
        counts = [freq[last, p] for p in pairs]
        return counts if sum(counts) else [prior[p] for p in pairs]

    markov = [
        F.normalize(tensor([distribution(r[3]) for r in rows if r[0] == s]).float(), p=1, dim=1)
        for s in range(4)
    ]
    print(
        json.dumps(
            dict(
                sizes=[len(r[2]) for r in data],
                pairs=len(pairs),
                unseen=[int((r[2] < 0).sum()) for r in data],
            )
        ),
        flush=True,
    )
    return data, phrases, markov, pairs


def score(seed, arm, prob, data, pairs, calls=None):
    # Fit confidence on split 1 and select the threshold on split 2.
    def raw(i):
        p = prob[i]
        top, idx = p.topk(2)
        x = torch.stack(
            (top[:, 0], top[:, 0] - top[:, 1], -(p * p.clamp_min(1e-8).log()).sum(1)), 1
        )
        return x, idx[:, 0] != data[i][2]

    x, bad = raw(1)
    mu, std, w = logistic(x, bad)

    def calibrated(i):
        x, bad = raw(i)
        confidence = 1 - (((x - mu) / std) @ w[:-1] + w[-1]).sigmoid()
        return confidence, bad

    t, bounds = certificate(*calibrated(2), grid=(0.8, 0.9, 0.95, 0.98))
    conf, bad = calibrated(3)
    keep = conf >= t
    n = int(keep.sum())
    errors = int((keep & bad).sum())
    empty = prob[3].argmax(1) == pairs.index((END, END))
    print(
        json.dumps(
            dict(
                seed=seed,
                empty_kept=int((keep & empty).sum()),
                e5_calls=calls,
                arm=arm,
                hits=int((~bad).sum()),
                brier=float((conf - (~bad).float()).square().mean()),
                threshold=t,
                bounds=bounds,
                accepted=n,
                errors=errors,
                upper=upper(errors, n, 0.05),
            )
        ),
        flush=True,
    )
    return mu, std, w, t


def process_inputs(table, data, forecast):
    h = [torch.cat((table[ix].flatten(1), gaps), 1) for ix, gaps, _ in data]
    if forecast is not None:
        with torch.no_grad():
            h = [
                torch.cat((row, forecast(table[ix])), 1)
                for row, (ix, _, _) in zip(h, data, strict=True)
            ]
    return h


def train_head(h, labels, pairs, selective=False):
    confidence = None
    net = nn.Sequential(
        nn.LayerNorm(h.size(1)),
        nn.Linear(h.size(1), 96),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(96, len(pairs)),
    ).cuda()
    params = list(net.parameters())
    if selective:
        from akasha_model.foresight import selective_cost

        # The auxiliary output shares the hidden representation without changing the label set.
        confidence = nn.Linear(96, 1).cuda()
        params.extend(confidence.parameters())
    body = net[:-1]
    opt = torch.optim.AdamW(params, lr=0.002, fused=True)
    for _ in range(320):
        idx = torch.randint(len(h), (96,), device="cuda")
        hidden = body(h[idx])
        logits = net[-1](hidden)
        target = labels[idx]
        loss = F.cross_entropy(logits, target)
        if selective:
            loss = loss + 0.4 * selective_cost(logits, confidence(hidden).flatten(), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net, confidence


def fit(seed, arm, table, data, pairs, *, directory=ROOT, forecast=None, selective=False):
    torch.manual_seed(seed)
    h = process_inputs(table, data, forecast)
    net, confidence = train_head(h[0], data[0][2], pairs, selective)
    body = net[:-1]
    with torch.no_grad():
        prob = [net(x).softmax(1) for x in h]
        if selective:
            success = [confidence(body(x)).flatten() for x in h]
    params = score(seed, arm, prob, data, pairs)
    state = dict(head=net.state_dict(), labels=pairs, calibration=params)
    if selective:
        state["confidence"] = confidence.state_dict()
    torch.save(state, directory / f"bpi-{arm}-{seed}.pt")
    return (prob, success) if selective else prob


@torch.no_grad()
def baseline(phrases, seed):
    v = base().cuda().eval()
    v.load_state_dict(load(OUT / f"v0-{seed}.pt"))
    tok = ByteTokenizer()
    x = nn.utils.rnn.pad_sequence(
        [torch.tensor(tok(t, add_special_tokens=True)["input_ids"]) for t in phrases],
        batch_first=True,
    ).cuda()
    mask = x != 0
    z = v.encoder(x, mask).last_hidden_state
    pooled = F.normalize((z * mask[..., None]).sum(1), dim=1)
    return F.pad(pooled, (0, 384 - pooled.size(1)))


def routed(seed, probs, data, pairs):
    # Fit a separate process-specific gate on December examples with known targets.
    x = [gaps.cpu().numpy() for _, gaps, _ in data]
    y = data[1][2]
    known = y >= 0
    gain = probs["e5"][1].clamp_min(1e-8).log() - probs["temporal"][1].clamp_min(1e-8).log()
    gate = Gate.fit(
        x[1][known.cpu().numpy()], gain[known].gather(1, y[known, None]).flatten().cpu().numpy()
    )
    out = []
    for i, desc in enumerate(x):
        use = torch.tensor([gate.use_e5(row) for row in desc], device="cuda")
        out.append(torch.where(use[:, None], probs["e5"][i], probs["temporal"][i]))
    params = score(seed, "cascade_time", out, data, pairs, int(use.sum()))
    torch.save(
        dict(
            weight=torch.from_numpy(gate.weight),
            intercept=gate.intercept,
            cutoff=gate.cutoff,
            calibration=params,
        ),
        ROOT / f"bpi-gate-{seed}.pt",
    )


def main(path):
    data, phrases, markov, pairs = load_data(path)
    score(0, "last", markov, data, pairs)
    e5 = embed(phrases)
    teacher = torch.stack([e5[t] for t in phrases])
    ids = torch.tensor([trigrams(t, 64) for t in phrases], device="cuda")
    for seed in SEEDS:
        fit(seed, "v0", baseline(phrases, seed), data, pairs)
        # Keep the vocabulary frozen to pairs observed in the training inputs.
        codes = torch.zeros(len(phrases), 384, device="cuda")
        known = data[0][0].unique()
        codes[known, torch.arange(len(known), device="cuda")] = 1
        fit(seed, "onehot", codes, data, pairs)
        probs = {"e5": fit(seed, "e5", teacher, data, pairs)}
        for arm in ("decision", "context", "temporal"):
            with torch.no_grad():
                model = student(seed, arm) if arm == "decision" else restore_student(seed, arm)
                table = model(ids)
            probs[arm] = fit(seed, arm, table, data, pairs)
        routed(seed, probs, data, pairs)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
