"""Matched direct forecast, temporal imitation, and business stress ablations."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from branch_official import Branch
from delta_fit import contexts, heads
from event_data import BANK, RELATIONS
from foresight_roll import domains, frozen
from jointcast_views import augmented
from latent_fit import load
from relay_fit import training
from repair_fit import restore
from suffix_fit import restore as restore_suffix
from torch.nn import functional as F

from akasha_model.history_fusion import trigrams
from akasha_model.jointcast import JointCast, forecast_loss, temporal_loss
from akasha_model.scaleup import schedule

ROOT = Path("runs/jointcast")
KINDS = ("again", "three", "time", "robust", "joint")


def grams(texts):
    return torch.tensor([trigrams(t, 64) for t in texts], device="cuda")


@torch.no_grad()
def trajectory(first, seq, bank, codes):
    result = []
    for h in range(3):
        value = first(seq)
        result.append(value)
        if h < 2:
            guess = (value @ bank.T).argmax(-1)
            seq = torch.cat((seq[:, 1:], codes[guess, None]), 1)
    return torch.stack(result, 1)


def fit(seed, kind, source, bias, train, windows, views, first, phrases):
    temporal = kind in ("time", "joint")
    robust = kind in ("robust", "joint")
    torch.manual_seed(seed)
    model = JointCast(len(train), kind != "again").cuda()
    model.net.load_state_dict(source.net.state_dict())
    net = model.net
    opt = torch.optim.AdamW(
        [
            dict(params=net.encoder.parameters(), lr=0.00025),
            dict(params=net.first.parameters(), lr=0.0003),
            dict(params=net.head.parameters(), lr=0.0007),
            dict(params=model.tail.parameters() if model.tail is not None else [], lr=0.001),
        ],
        weight_decay=0.02,
        fused=True,
    )
    torch.manual_seed(seed)
    sizes = [len(w[1]) for w in windows]
    words, meaning = phrases
    for step, (domain, idx) in enumerate(schedule(sizes, seed)):
        keys, x, y, z, table, codes = windows[domain]
        idx = idx.cuda()
        prefix, labels = x[idx], y[idx]
        forecast = model.horizons(net.encoder(keys[prefix]))
        loss = 0.25 * forecast_loss(forecast, z, labels)
        t = step % len(train)
        name, ids, goal, options, _, teacher = train[t]
        i = torch.randint(len(ids), (48,), device="cuda")
        batch = ids[i]
        if robust:
            # One third of each fixed-size minibatch is perturbed.
            batch = torch.cat((batch[:32], views[name][(step // len(train)) % 2, i[32:]]))
        scores = model.decide(t, batch, options, bias[name])
        loss = (
            loss
            + 0.3 * F.cross_entropy(scores, goal[i])
            + 4
            * F.kl_div(
                (scores / 2).log_softmax(1), (teacher[0][i] / 2).softmax(1), reduction="batchmean"
            )
        )
        if temporal:
            target = trajectory(first, table[prefix], z, codes)
            loss = loss + 0.12 * temporal_loss(forecast, target, labels >= 0)
            loss = loss + 0.1 * (1 - (net.encoder(words) * meaning).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    print(
        seed,
        kind,
        step + 1,
        sum(p.numel() for p in model.parameters()),
        float(loss.detach()),
        flush=True,
    )
    torch.save(
        dict(tasks=[b[0] for b in train], kind=kind, bias=bias, model=model.state_dict()),
        ROOT / f"{kind}-{seed}.pt",
    )


def main(folder):
    ROOT.mkdir(exist_ok=True, parents=True)
    parts = partitions(folder)
    rows = parts["train"]
    ds = decoders(rows)
    data = list(domains())
    assert sum(len(w[1]) for w in data) == 343940
    aug = augmented(rows)
    words = grams(s for group in BANK + RELATIONS for s in group)
    for seed in SEEDS:
        source, bias = restore(seed, "continued", ds)
        _, _, _, old, _ = components(seed)
        inputs = contexts(seed, "train", parts, ds, restore_suffix(seed, ds), old["weight"])
        views = {k: aug[:, v[0]] for k, v in inputs.items()}
        teacher = Branch().students(seed, ds)["candidates"]["fix"]
        train = training(rows, inputs, ds, heads(seed, ds), teacher)
        encoder = teacher.base.encoder
        first = frozen(seed, "scale").first
        windows = [
            (keys, x, y, z, encoder(keys), encoder(grams(targets)))
            for keys, x, y, z, targets in data
        ]
        for kind in KINDS:
            fit(seed, kind, source, bias, train, windows, views, first, (words, encoder(words)))


class Candidate:
    needs_prior = False

    def __init__(self, seed, kind, ds):
        state = load(ROOT / f"{kind}-{seed}.pt")
        assert kind in KINDS and state["kind"] == kind and state["tasks"] == list(ds)
        self.model = JointCast(len(ds), kind != "again").cuda()
        self.model.load_state_dict(state["model"])
        self.model.eval().requires_grad_(False)
        self.bias = state["bias"]
        self.index = {t: i for i, t in enumerate(ds)}

    def __call__(self, name, read, ids, prior):
        return self.model.decide(self.index[name], ids, read.options, self.bias[name]), None


if __name__ == "__main__":
    main(Path(sys.argv[1]))
