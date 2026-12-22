"""Train compact continuations and residuals using fixed typed decision splits."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from adaptive_official import SEEDS, components, decoders, partitions
from branch_official import Branch
from delta_fit import contexts, heads
from foresight_roll import domains
from latent_fit import load
from relay_fit import fit as transfer
from relay_fit import restore_compact, training
from repair_folds import ROOT
from suffix_fit import restore as restore_suffix

from akasha_model.refeed import folds
from akasha_model.relay import Transfer
from akasha_model.repair import (
    Repair,
    indicator,
    project_residual,
    projected,
    repair_loss,
    selected_target,
)

STUDENTS = ("continued", "select", "verified")
PROJECTIONS = {"project": "soft", "continued_project": "continued"}
PATCHES = {
    "latent": ("soft", "latent"),
    "stack": ("soft", "posterior"),
    "select_stack": ("select", "posterior"),
    "verified_stack": ("verified", "posterior"),
}


def held_data(seed, rows):
    state = load(ROOT / f"held-{seed}.pt")
    np.testing.assert_array_equal(folds(rows, seed), state["split"].cpu().numpy())
    assert set(state["records"]) == {r["workflow"] for r in rows}
    for name, (ix, large, small) in state["records"].items():
        assert ix.tolist() == [i for i, r in enumerate(rows) if r["workflow"] == name]
        assert large.shape == small.shape and len(ix) == len(large)
        assert torch.isfinite(large).all() and torch.isfinite(small).all()
    return state["records"]


def restore(seed, kind, ds):
    if kind == "soft":
        return restore_compact(seed, kind, ds)
    state = load(ROOT / f"{kind}-{seed}.pt")
    assert kind == state["kind"] and list(ds) == state["tasks"]
    net = Transfer(len(ds), False).cuda()
    net.load_state_dict(state["model"])
    return net.eval().requires_grad_(False), state["bias"]


class Repaired:
    needs_prior = False

    def __init__(self, seed, kind, ds):
        source, patch = PATCHES.get(kind, (kind, None))
        self.projection = None
        if kind in PROJECTIONS:
            source = PROJECTIONS[kind]
            self.projection = load(ROOT / f"project-{source}-{seed}.pt")
        self.model, self.bias = restore(seed, source, ds)
        self.index = {t: i for i, t in enumerate(ds)}
        self.tables = {name: indicator(d.options) for name, d in ds.items()}
        self.patch = None
        if patch:
            self.patch = Repair(len(ds), patch == "latent").cuda()
            self.patch.load_state_dict(load(ROOT / f"patch-{patch}-{seed}.pt"))
            self.patch.eval().requires_grad_(False)

    def __call__(self, name, read, ids, prior):
        t = self.index[name]
        out = self.model(t, ids, read.options, self.bias[name], None)
        scores, _, _, hidden = out
        if self.projection is not None:
            return projected(out, *self.projection[name], self.tables[name]), None
        if self.patch is not None:
            scores, _ = self.patch(t, scores, self.tables[name], hidden)
        return scores, None


@torch.no_grad()
def targets(seed, train, source, bias, held):
    batches = {k: [] for k in STUDENTS}
    corrections = []
    for t, (name, ids, y, options, _, teacher) in enumerate(train):
        scores = teacher[0]
        anchor, _, _, h = source(t, ids, options, bias[name], None)
        _, large, small = held[name]
        assert small.shape == scores.shape
        stats = {}
        for kind in STUDENTS:
            if kind == "continued":
                target = scores
            else:
                target, trust = selected_target(
                    anchor, scores, options, y, large if kind == "verified" else None
                )
                stats[kind] = int(trust.sum())
            batches[kind].append((name, ids, y, options, None, (target, None, None, None)))
        corrections.append((anchor, h, small, y, options, indicator(options)))
        print(json.dumps(dict(seed=seed, workflow=name, fields=len(y) * 5, **stats)), flush=True)
    return batches, corrections


def refine(seed, mode, corrections):
    torch.manual_seed(seed)
    net = Repair(len(corrections), mode == "latent").cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.04, fused=True)
    for step in range(320):
        t = step % len(corrections)
        anchor, h, small, y, options, table = corrections[t]
        i = torch.randint(len(y), (48,), device="cuda")
        base = (anchor if net.latent else small)[i]
        out = net(t, base, table, h[i] if net.latent else None)
        loss = repair_loss(out, base, y[i], options)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    torch.save(net.state_dict(), ROOT / f"patch-{mode}-{seed}.pt")


@torch.no_grad()
def project(seed, train, ds):
    for kind in PROJECTIONS.values():
        model, bias = restore(seed, kind, ds)
        layers = {}
        for t, (name, ids, y, options, _, teacher) in enumerate(train):
            out = model(t, ids, options, bias[name], None)
            layers[name] = project_residual(out, teacher[0], options, y)
        assert all(torch.isfinite(v).all() for pair in layers.values() for v in pair)
        torch.save(layers, ROOT / f"project-{kind}-{seed}.pt")
        print(seed, kind, "projected", flush=True)


def main(folder, project_only=False):
    parts = partitions(folder)
    rows = parts["train"]
    ds = decoders(rows)
    if not project_only:
        windows = [(keys, x, y[:, 0], z) for keys, x, y, z, _ in domains()]
        assert sum(len(x) for _, x, _, _ in windows) == 343940
    for seed in SEEDS:
        held = held_data(seed, rows)
        model, bias = restore_compact(seed, "soft", ds)
        _, _, _, old, _ = components(seed)
        data = contexts(seed, "train", parts, ds, restore_suffix(seed, ds), old["weight"])
        candidates = Branch().students(seed, ds)["candidates"]
        teacher = candidates["fix"]
        train = training(rows, data, ds, heads(seed, ds), teacher)
        if project_only:
            project(seed, train, ds)
            continue
        batches, corrections = targets(seed, train, model, bias, held)
        source = SimpleNamespace(net=model.net, state={"bias": bias})
        for kind, items in batches.items():
            net = transfer(seed, "soft", items, source, windows, save=False)
            torch.save(
                dict(tasks=list(ds), kind=kind, bias=bias, model=net.state_dict()),
                ROOT / f"{kind}-{seed}.pt",
            )
        # Refit the exact fold architecture from the matching full native models.
        clean = candidates["direct"]
        proxy = []
        for t, (name, ids, y, options, _, _) in enumerate(train):
            state = clean.state
            scores, _ = clean.net(
                t, ids, options, state["bias"][name], state["bank"], state["codes"]
            )
            proxy.append((name, ids, y, options, None, (scores, None, None, None)))
        net = transfer(seed, "soft", proxy, candidates["light"], windows, save=False)
        torch.save(
            dict(
                tasks=list(ds),
                kind="proxy",
                bias=candidates["light"].state["bias"],
                model=net.state_dict(),
            ),
            ROOT / f"proxy-{seed}.pt",
        )
        for mode in ("latent", "posterior"):
            refine(seed, mode, corrections)
        project(seed, train, ds)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--project-only" in sys.argv[2:])
