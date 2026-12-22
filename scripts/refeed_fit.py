"""Train controlled decision heads and a cross-fitted, transferable success model."""

import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, components, decoders, partitions
from delta_fit import contexts, heads
from episode_audit import tuple_index
from event_data import BANK, check_splits
from foresight_fit import training_features
from foresight_roll import ORIGINS, frozen
from history_fit import DEST, features, memory
from latent_fit import load
from refeed_roll import ROOT, predictors
from scaleup_fit import trained
from suffix_fit import restore
from torch import nn
from torch.nn import functional as F

from akasha_model.foresight import Decision, preserve, state_loss
from akasha_model.refeed import evidence_features, folds, selective_distill, tiers
from akasha_model.stream_risk import _fit

# encoder, feedback, selective distillation, out-of-fold risk
CONFIG = {
    "greedy": ("scale", "greedy", False, False),
    "soft": ("scale", "soft", False, False),
    "select": ("scale", "soft", True, False),
    "guard": ("scale", "soft", True, True),
    "tiny": ("compact", "greedy", False, False),
    "small": ("compact", "soft", False, False),
    "protected": ("compact", "soft", True, True),
}


def cross_fit(seed, rows, tasks):
    # The original encoders, prior and readouts saw ALL training labels.
    # Only generic frozen E5 and the Cartesian schema may cross these folds.
    vec, _ = load(DEST / "train.pt")
    assert len(vec) == len(rows)
    fold = folds(rows, seed)
    x = torch.empty(len(rows), 6 + len(tasks), device="cuda")
    success = torch.empty(len(rows), device="cuda")
    seen = np.zeros(len(rows), dtype=int)
    torch.manual_seed(seed)
    for task, (name, decoder) in enumerate(tasks.items()):
        indices = np.array([i for i, row in enumerate(rows) if row["workflow"] == name])
        options = decoder.options
        fields = torch.arange(5, device="cuda")
        labels = torch.tensor(
            [[q["label"] for q in rows[i]["questions"]] for i in indices], device="cuda"
        )
        y = tuple_index(labels, options)
        source = vec[indices].flatten(1)
        for k in range(5):
            test = fold[indices] == k
            train = torch.tensor(np.flatnonzero(~test), device="cuda")
            assert len(train) and test.any()
            held = indices[test]
            net = nn.Sequential(
                nn.LayerNorm(1152),
                nn.Linear(1152, 96),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(96, 25),
            ).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=True)
            for _ in range(96):
                idx = train[torch.randint(len(train), (48,), device="cuda")]
                logits = net(source[idx]).view(-1, 5, 5)[:, fields, options].sum(-1)
                loss = F.cross_entropy(logits, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                scores = net.eval()(source[test]).view(-1, 5, 5)[:, fields, options].sum(-1)
                x[held, :6] = evidence_features(scores, options)
                x[held, 6:] = torch.eye(len(tasks), device="cuda")[task]
                success[held] = (scores.argmax(1) == y[test]).float()
                seen[held] += 1
    assert (seen == 1).all()
    w = _fit(x.cpu().double().numpy(), success.cpu().numpy())
    print("OOF", seed, np.bincount(fold).tolist(), int(success.sum()), flush=True)
    return torch.tensor(w, device="cuda", dtype=torch.float32)


class Candidate:
    def __init__(self, seed, kind, tasks, encoder, predict):
        self.encoder = encoder
        self.predict = predict
        self.head = Decision(len(tasks)).cuda()
        state = load(ROOT / f"{kind}-{seed}.pt")
        assert list(tasks) == state["tasks"] and state["config"] == CONFIG[kind]
        self.head.load_state_dict(state["head"])
        self.head.eval().requires_grad_(False)
        self.index = {k: i for i, k in enumerate(tasks)}
        self.weight = state["risk"] if CONFIG[kind][-1] else None

    def __call__(self, t, reader, ids, prior):
        task = self.index[t]
        x = self.encoder(ids)
        anchor = reader(features("plain", None, None, x, None), prior)
        scores, _ = self.head(task, x, self.predict(x), anchor, reader.options, False)
        if self.weight is None:
            return scores, None
        z = evidence_features(scores, reader.options)
        return scores, z @ self.weight[:6] + self.weight[6 + task]


def fit(seed, kind, tasks, mem, train, status, links, weight):
    _, mode, selective, _ = CONFIG[kind]
    torch.manual_seed(seed)
    head = Decision(len(tasks)).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, fused=True, weight_decay=0.02)
    for step in range(320):
        task = step % len(tasks)
        x, futures, anchor, teacher, y, options, margin = train[task]
        i = torch.randint(len(y), (48,), device="cuda")
        a = anchor[i]
        labels = y[i]
        scores, _ = head(task, x[i], futures[mode][i], a, options, False)
        if selective:
            loss = selective_distill(scores, a, teacher[i], labels, margin[i])
        else:
            loss = F.cross_entropy(scores, labels) + 0.6 * preserve(scores, a, teacher[i], labels)
        k = torch.randint(len(status), (64,), device="cuda")
        agree = torch.rand(64, device="cuda") < 0.5
        other = 6 * torch.randint(len(BANK), (64,), device="cuda") + ((k % 6) ^ (~agree).long())
        link = torch.cat([v[torch.randint(len(v), (16,), device="cuda")] for v in links])
        rel = torch.arange(4, device="cuda").repeat_interleave(16)
        loss = loss + 0.20 * state_loss(head, mem, status[k], status[other], link, agree, rel)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    print(seed, kind, float(loss.detach()), flush=True)
    # Risk is post hoc. Identical logits in both arms by construction.
    for name in ("select", "guard") if kind == "select" else (kind,):
        torch.save(
            dict(tasks=list(tasks), config=CONFIG[name], head=head.state_dict(), risk=weight),
            ROOT / f"{name}-{seed}.pt",
        )


def consensus(row):
    probs = [sorted(q["target"]) for q in row["questions"]]
    return min(p[-1] - p[-2] for p in probs)


def main(folder):
    check_splits()
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        weight = cross_fit(seed, parts["train"], ds)
        _, _, _, old, _ = components(seed)
        data = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        readers = heads(seed, ds)
        mem = memory(seed, ds)
        for origin in ORIGINS:
            net = trained(seed, origin).requires_grad_(False)
            model = frozen(seed, origin)
            pred = predictors(origin, seed, model)
            train, status, links = training_features(parts, data, net, readers, mem, model)
            counts = np.zeros(3, dtype=int)
            for i, (ix, *_) in enumerate(data.values()):
                x, futures, a, e, y, _ = train[i]
                for mode in ("greedy", "soft"):
                    futures[mode] = pred[mode](x)
                margin = torch.tensor([consensus(parts["train"][j]) for j in ix], device="cuda")
                counts += [int(v.sum()) for v in tiers(a, e, y, margin)]
                train[i] = (*train[i], margin)
            print("tiers", seed, origin, counts, flush=True)
            for name, config in CONFIG.items():
                if config[0] == origin and name != "guard":
                    fit(seed, name, ds, mem, train, status, links, weight)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
