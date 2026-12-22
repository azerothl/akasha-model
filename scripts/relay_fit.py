"""Matched fine-tuning with paired future supervision and frozen 344k targets."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from branch_official import Branch
from delta_fit import contexts, heads
from episode_audit import tuple_index
from foresight_roll import domains
from latent_fit import load
from suffix_fit import restore
from torch.nn import functional as F

from akasha_model.relay import Transfer, distillation, hidden, pair_indices
from akasha_model.scaleup import schedule

ROOT = Path("runs/relay")
KINDS = ("ce", "soft", "pairs", "structure")


def restore_compact(seed, kind, tasks):
    state = load(ROOT / f"{kind}-{seed}.pt")
    assert state["tasks"] == list(tasks) and state["kind"] == kind
    model = Transfer(len(tasks), kind in ("pairs", "structure")).cuda()
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False), state["bias"]


class Compact:
    needs_prior = False

    def __init__(self, seed, kind, ds):
        self.model, self.bias = restore_compact(seed, kind, ds)
        self.index = {t: i for i, t in enumerate(ds)}
        self.indices = {t: pair_indices(d.options) for t, d in ds.items()}

    def __call__(self, name, read, ids, prior):
        out = self.model(self.index[name], ids, read.options, self.bias[name], self.indices[name])
        return out[0], None


@torch.no_grad()
def training(rows, data, ds, readers, teacher):
    result = []
    for name, d in ds.items():
        ix, _, ids, prior = data[name]
        y = torch.tensor([[q["label"] for q in rows[j]["questions"]] for j in ix], device="cuda")
        labels = tuple_index(y, d.options)
        scores, _ = teacher(name, readers[name]["plain"], ids, prior)
        segments = teacher.base.encoder(ids)
        future = teacher.predict(segments)
        h = hidden(teacher.base.head, segments, future)
        result.append(
            (name, ids, labels, d.options, pair_indices(d.options), (scores, segments, future, h))
        )
    return result


def fit(seed, kind, train, source, windows, *, save=True):
    torch.manual_seed(seed)
    net = Transfer(len(train), kind in ("pairs", "structure")).cuda()
    net.net.load_state_dict(source.net.state_dict())
    align = torch.nn.Linear(64, 64, bias=False).cuda()
    opt = torch.optim.AdamW(
        [
            dict(params=net.net.encoder.parameters(), lr=0.00025),
            dict(params=net.net.first.parameters(), lr=0.0003),
            dict(params=net.net.head.parameters(), lr=0.0007),
            dict(params=align.parameters(), lr=0.001),
            dict(params=net.pair.parameters() if net.pair is not None else [], lr=0.001),
        ],
        weight_decay=0.02,
        fused=True,
    )
    torch.manual_seed(seed)
    for step, (domain, idx) in enumerate(schedule([len(x) for _, x, _, _ in windows], seed)):
        keys, x, y, z = windows[domain]
        idx = idx.cuda()
        forecast = net.net.first(net.net.encoder(keys[x[idx]]))
        process = F.cross_entropy(forecast @ z.T / 0.08, y[idx])
        t = step % len(train)
        name, ids, labels, options, indices, teacher = train[t]
        i = torch.randint(len(ids), (48,), device="cuda")
        out = net(t, ids[i], options, source.state["bias"][name], indices)
        loss = (
            distillation(
                out,
                tuple(v[i] if v is not None else None for v in teacher),
                labels[i],
                indices,
                kind,
                align,
            )
            + 0.25 * process
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    print(seed, kind, step + 1, float(loss.detach()), flush=True)
    if not save:
        return net
    torch.save(
        dict(
            model=net.state_dict(),
            bias=source.state["bias"],
            tasks=[r[0] for r in train],
            kind=kind,
        ),
        ROOT / f"{kind}-{seed}.pt",
    )


def main(folder, control_only=False):
    ROOT.mkdir(exist_ok=True, parents=True)
    parts = partitions(folder)
    ds = decoders(parts["train"])
    windows = [(keys, x, y[:, 0], z) for keys, x, y, z, _ in domains()]
    assert sum(len(x) for _, x, _, _ in windows) == 343940
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        data = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        models = Branch().students(seed, ds)["candidates"]
        train = training(parts["train"], data, ds, heads(seed, ds), models["fix"])
        for kind in KINDS:
            if control_only and kind != "ce":
                continue
            fit(seed, kind, train, models["light"], windows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--control-only" in sys.argv[2:])
