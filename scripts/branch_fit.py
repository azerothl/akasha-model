"""Distill a separate E5 correction module without updating either reference checkpoint."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from branch_native import ROOT
from delta_fit import contexts, heads
from episode_audit import tuple_index
from foresight_fit import Candidate as Short
from foresight_roll import ORIGINS, frozen
from history_fit import features
from refeed_fit import Candidate as Greedy
from refeed_roll import predictors
from scaleup_fit import trained
from suffix_fit import restore

from akasha_model.branch import Specialist, correction_targets, specialist_loss


def reference(seed, origin, ds, net, roll):
    if origin == "compact":
        return Short(seed, "short", ds, net, roll), roll.first
    fn = predictors(origin, seed, roll)["greedy"]
    return Greedy(seed, "greedy", ds, net, fn), fn


@torch.no_grad()
def training(rows, data, ds, readers, base, predict):
    results = []
    for name, d in ds.items():
        ix, vec, ids, prior = data[name]
        y = torch.tensor([[q["label"] for q in rows[j]["questions"]] for j in ix], device="cuda")
        labels = tuple_index(y, d.options)
        read = readers[name]["plain"]
        x = base.encoder(ids)
        future = predict(x)
        teacher = read(features("plain", None, None, vec, None), prior)
        native, _ = base(name, read, ids, prior)
        fix, target = correction_targets(native, teacher, y, d.options)
        results.append((x, future, native, labels, d.options, fix, target))
    return results


def fit(seed, origin, ds, train):
    torch.manual_seed(seed)
    module = Specialist(len(ds)).cuda()
    opt = torch.optim.AdamW(module.parameters(), lr=0.001, fused=True, weight_decay=0.02)
    for step in range(320):
        t = step % len(ds)
        x, future, native, y, options, fix, target = train[t]
        i = torch.randint(len(y), (48,), device="cuda")
        out = module(t, x[i], future[i], native[i], options)
        loss = specialist_loss(*out, native[i], y[i], fix[i], target[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    print(seed, origin, sum(int(row[-2].sum()) for row in train), float(loss.detach()), flush=True)
    torch.save(
        dict(tasks=list(ds), specialist=module.state_dict()), ROOT / f"delta-{origin}-{seed}.pt"
    )


def main(folder):
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        data = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        readers = heads(seed, ds)
        for origin in ORIGINS:
            net = trained(seed, origin).requires_grad_(False)
            base, predict = reference(seed, origin, ds, net, frozen(seed, origin))
            inputs = training(parts["train"], data, ds, readers, base, predict)
            fit(seed, origin, ds, inputs)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
