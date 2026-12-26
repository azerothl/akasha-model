"""Matched decision updates on frozen encoders, from the official training partition only."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from delta_fit import contexts, heads
from event_data import BANK, RELATIONS, check_splits
from foresight_data import ROOT
from foresight_roll import ORIGINS, frozen
from history_fit import DEST, features, memory
from latent_fit import load
from scaleup_fit import teachers, trained
from suffix_fit import restore
from torch.nn import functional as F

from akasha_model.foresight import Decision, preserve, selective_cost, state_loss

# origin, horizons, explicit memory, preserve correct decisions, joint abstention
CONFIG = {
    "control": ("scale", 0, False, False, False),
    "single": ("scale", 1, False, False, False),
    "roll": ("scale", 3, False, False, False),
    "state": ("scale", 3, True, False, False),
    "retain": ("scale", 3, True, True, False),
    "safe": ("scale", 3, True, True, True),
    "short": ("compact", 1, False, False, False),
    "slim": ("compact", 3, True, True, True),
}


def predict_future(model, x, horizons):
    if horizons == 0:
        return torch.zeros_like(x[:, 0])
    if horizons == 1:
        return model.first(x)
    return model.pooled(x)


class Candidate:
    def __init__(self, seed, kind, tasks, encoder, model):
        self.encoder = encoder
        self.model = model
        self.horizons = CONFIG[kind][1]
        self.selective = CONFIG[kind][-1]
        self.head = Decision(len(tasks)).cuda()
        state = load(ROOT / f"{kind}-{seed}.pt")
        assert list(tasks) == state["tasks"] and state["config"] == CONFIG[kind]
        self.head.load_state_dict(state["head"])
        self.head.eval().requires_grad_(False)
        self.index = {k: i for i, k in enumerate(tasks)}

    def __call__(self, t, reader, ids, prior):
        x = self.encoder(ids)
        anchor = reader(features("plain", None, None, x, None), prior)
        pred = predict_future(self.model, x, self.horizons)
        return self.head(self.index[t], x, pred, anchor, reader.options, self.selective)


@torch.no_grad()
def training_features(parts, data, net, readers, mem, model):
    anchors = teachers(parts["train"], data, net, readers, mem)
    train = []
    for t, (_, _, ids, _) in data.items():
        y, pair = anchors[t]
        teacher, anchor = pair["plain"]
        x = net(ids)
        futures = {n: predict_future(model, x, n) for n in (0, 1, 3)}
        train.append((x, futures, anchor, teacher, y, readers[t]["plain"].options))
    _, grams = load(DEST / "phrases.pt")
    n = 6 * len(BANK)
    short = net(grams[-n - sum(map(len, RELATIONS)) :])
    return train, short[:n], short[n:].split(list(map(len, RELATIONS)))


def fit(seed, kind, tasks, mem, train, status, links):
    _, horizons, explicit, retain, selective = CONFIG[kind]
    torch.manual_seed(seed)
    head = Decision(len(tasks)).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, fused=True, weight_decay=0.02)
    for step in range(320):
        task = step % len(tasks)
        x, futures, anchor, teacher, y, options = train[task]
        i = torch.randint(len(y), (48,), device="cuda")
        a = anchor[i]
        labels = y[i]
        scores, success = head(task, x[i], futures[horizons][i], a, options, selective)
        loss = F.cross_entropy(scores, labels)
        # Shared sampling schedule even when a loss is disabled.
        k = torch.randint(len(status), (64,), device="cuda")
        agree = torch.rand(64, device="cuda") < 0.5
        other = 6 * torch.randint(len(BANK), (64,), device="cuda") + ((k % 6) ^ (~agree).long())
        link = torch.cat([v[torch.randint(len(v), (16,), device="cuda")] for v in links])
        rel = torch.arange(4, device="cuda").repeat_interleave(16)
        if explicit:
            loss = loss + 0.20 * state_loss(head, mem, status[k], status[other], link, agree, rel)
        if retain:
            loss = loss + 0.6 * preserve(scores, a, teacher[i], labels)
        if selective:
            loss = loss + 0.4 * selective_cost(scores, success, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    print(seed, kind, float(loss.detach()), flush=True)
    torch.save(
        dict(tasks=list(tasks), config=CONFIG[kind], head=head.state_dict()),
        ROOT / f"{kind}-{seed}.pt",
    )


def main(folder):
    check_splits()
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        data = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        readers = heads(seed, ds)
        mem = memory(seed, ds)
        for origin in ORIGINS:
            net = trained(seed, origin).requires_grad_(False)
            model = frozen(seed, origin)
            inputs = training_features(parts, data, net, readers, mem, model)
            for k, cfg in CONFIG.items():
                if cfg[0] == origin:
                    fit(seed, k, ds, mem, *inputs)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
