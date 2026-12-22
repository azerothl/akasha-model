"""Continue two compact checkpoints, holding updates and examples fixed."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from branch_official import Branch
from delta_fit import contexts, heads
from event_data import BANK, RELATIONS, check_splits
from foresight_roll import domains, frozen
from history_fit import memory
from jointcast_fit import Candidate as Parent
from jointcast_fit import grams, trajectory
from jointcast_views import augmented
from latent_fit import load
from relay_fit import training
from suffix_fit import restore
from torch.nn import functional as F

from akasha_model.flow import Flow, memory_loss, memory_targets
from akasha_model.jointcast import forecast_loss, temporal_loss
from akasha_model.scaleup import schedule

ROOT = Path("runs/flow")
PARENTS = {"t": "time", "j": "joint"}
KINDS = tuple(f"{prefix}_{name}" for prefix in PARENTS for name in ("more", "flow", "mem"))


@torch.no_grad()
def lessons(seed, teacher, mem, steps):
    """Sample agreement and contradiction within each pair of opposite statuses."""
    rng = torch.Generator().manual_seed(seed)
    n = steps * 48

    def draw(maximum):
        return torch.randint(maximum, (n,), generator=rng)

    start = draw(6)
    last = start ^ draw(2)
    kind = torch.arange(n) % 4
    a = 6 * draw(len(BANK)) + start
    b = 6 * draw(len(BANK)) + last
    op = torch.zeros_like(kind)
    offset = len(BANK) * 6
    for i, group in enumerate(RELATIONS):
        op = torch.where(kind == i, offset + draw(len(group)), op)
        offset += len(group)
    idx = torch.stack((a, op, b), 1).cuda()
    truth = torch.where(kind == 3, start, last)
    truth[(kind == 1) & (start != last)] = 8
    truth[kind == 2] = 7
    words = grams(s for group in BANK + RELATIONS for s in group)
    target = teacher.base.encoder(words)
    distribution, operator = memory_targets(mem, teacher.base.head, target[idx])
    return (
        words,
        target,
        tuple(
            t.reshape(steps, 48, *t.shape[1:])
            for t in (idx, distribution, operator, truth.cuda(), kind.cuda())
        ),
    )


def fit(seed, kind, source, train, windows, views, first, mem, lesson):
    prefix, variant = kind.split("_")
    torch.manual_seed(seed)
    model = Flow(len(train), variant != "more").cuda()
    missing, extra = model.load_state_dict(source.model.state_dict(), strict=False)
    assert not extra and all(key.startswith("transition.") for key in missing)
    net = model.net
    opt = torch.optim.AdamW(
        [
            dict(params=net.encoder.parameters(), lr=0.00025),
            dict(params=net.first.parameters(), lr=0.0003),
            dict(params=net.head.parameters(), lr=0.0007),
            dict(params=model.tail.parameters(), lr=0.001),
            dict(params=model.transition.parameters() if model.transition else [], lr=0.001),
        ],
        weight_decay=0.02,
        fused=True,
    )
    words, meaning, examples = lesson
    torch.manual_seed(seed)
    for step, (domain, idx) in enumerate(schedule([len(w[1]) for w in windows], seed)):
        keys, x, y, z, table, codes = windows[domain]
        idx = idx.cuda()
        history, labels = x[idx], y[idx]
        forecast, conditional = model.train_forecast(net.encoder(keys[history]), z, labels)
        target = trajectory(first, table[history], z, codes)
        loss = (
            0.25 * forecast_loss(forecast, z, labels)
            + 0.12 * temporal_loss(forecast, target, labels >= 0)
            + 0.15 * conditional
        )
        encoded = net.encoder(words)
        loss = loss + 0.1 * (1 - (encoded * meaning).sum(-1)).mean()
        if variant == "mem":
            pairs, *rest = [v[step] for v in examples]
            loss = loss + 0.12 * memory_loss(mem, net.head, encoded[pairs], *rest)
        t = step % len(train)
        name, ids, goal, options, _, teacher = train[t]
        i = torch.randint(len(ids), (48,), device="cuda")
        batch = ids[i]
        if prefix == "j":
            batch = torch.cat((batch[:32], views[name][(step // len(train)) % 2, i[32:]]))
        scores = model.decide(t, batch, options, source.bias[name])
        loss = (
            loss
            + 0.3 * F.cross_entropy(scores, goal[i])
            + 4
            * F.kl_div(
                (scores / 2).log_softmax(1), (teacher[0][i] / 2).softmax(1), reduction="batchmean"
            )
        )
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
        dict(
            tasks=[b[0] for b in train],
            kind=kind,
            parent=PARENTS[prefix],
            bias=source.bias,
            model=model.state_dict(),
        ),
        ROOT / f"{kind}-{seed}.pt",
    )


def main(folder):
    check_splits()
    ROOT.mkdir(exist_ok=True, parents=True)
    parts = partitions(folder)
    rows = parts["train"]
    ds = decoders(rows)
    data = list(domains())
    assert sum(len(w[1]) for w in data) == 343940
    aug = augmented(rows)
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        inputs = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        views = {k: aug[:, v[0]] for k, v in inputs.items()}
        teacher = Branch().students(seed, ds)["candidates"]["fix"]
        train = training(rows, inputs, ds, heads(seed, ds), teacher)
        encoder = teacher.base.encoder
        first = frozen(seed, "scale").first
        windows = [
            (keys, x, y, z, encoder(keys), encoder(grams(targets)))
            for keys, x, y, z, targets in data
        ]
        mem = memory(seed, ds)
        lesson = lessons(seed, teacher, mem, len(schedule([len(w[1]) for w in data], seed)))
        parents = {k: Parent(seed, v, ds) for k, v in PARENTS.items()}
        for kind in KINDS:
            fit(seed, kind, parents[kind[0]], train, windows, views, first, mem, lesson)


class Candidate:
    needs_prior = False

    def __init__(self, seed, kind, ds):
        state = load(ROOT / f"{kind}-{seed}.pt")
        assert kind in KINDS and state["kind"] == kind and state["tasks"] == list(ds)
        assert state["parent"] == PARENTS[kind[0]]
        self.model = Flow(len(ds), not kind.endswith("_more")).cuda()
        self.model.load_state_dict(state["model"])
        self.model.eval().requires_grad_(False)
        self.index = {t: i for i, t in enumerate(ds)}
        self.bias = state["bias"]

    def __call__(self, name, read, ids, prior):
        return self.model.decide(self.index[name], ids, read.options, self.bias[name]), None


if __name__ == "__main__":
    main(Path(sys.argv[1]))
