"""Matched continuation and cross-encoder trajectory alignment from the two joint models."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from branch_official import Branch
from coadapt_fit import Candidate as Parent
from coadapt_fit import fit
from delta_fit import contexts, heads
from flow_fit import lessons
from foresight_roll import domains, frozen
from history_fit import memory
from jointcast_fit import grams
from jointcast_views import augmented
from latent_fit import load
from relay_fit import training
from suffix_fit import restore

from akasha_model.align import align_predictor
from akasha_model.coadapt import CoAdapt
from akasha_model.scaleup import schedule

ROOT = Path("runs/align")
PARENTS = ("large_joint", "small_joint")
KINDS = tuple(f"{base}_{mode}" for base in ("large", "small") for mode in ("more", "map"))


@torch.no_grad()
def pairs(left, right, windows, batches, seed):
    rng = torch.Generator().manual_seed(seed)
    for keys, x, *_ in windows:
        take = torch.randperm(len(x), generator=rng)[:4096]
        prefix = x[take]
        yield left.net.encoder(keys)[prefix], right.net.encoder(keys)[prefix]
    for _, ids, *_ in batches:
        yield left.net.encoder(ids), right.net.encoder(ids)


@torch.no_grad()
def training_data(parent, train, inputs, readers):
    data = []
    for name, ids, y, options, _, teacher in train:
        reader = readers[name]["plain"]
        prior = inputs[name][3] if parent.needs_prior else parent.bias[name]
        original = parent(name, reader, ids, prior)[0]
        data.append((name, ids, y, options, reader, prior, original, teacher[0]))
    return data


def main(folder):
    parts = partitions(folder)
    rows = parts["train"]
    ds = decoders(rows)
    aug = augmented(rows)
    data = list(domains())
    assert sum(len(w[1]) for w in data) == 343940
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        inputs = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        views = {k: aug[:, v[0]] for k, v in inputs.items()}
        reference = Branch().students(seed, ds)["candidates"]["fix"]
        readers = heads(seed, ds)
        train = training(rows, inputs, ds, readers, reference)
        encoder = reference.base.encoder
        first = frozen(seed, "scale").first
        windows = [
            (keys, x, y, z, encoder(keys), encoder(grams(targets)))
            for keys, x, y, z, targets in data
        ]
        mem = memory(seed, ds)
        lesson = lessons(seed, reference, mem, len(schedule([len(w[1]) for w in data], seed)))
        parents = [Parent(seed, k, ds) for k in PARENTS]
        for j, parent in enumerate(parents):
            batches = training_data(parent, train, inputs, readers)
            for kind in KINDS:
                if kind.startswith("large") != parent.needs_prior or (
                    "--resume" in sys.argv and (ROOT / f"{kind}-{seed}.pt").exists()
                ):
                    continue
                model = deepcopy(parent.model)
                mapped = kind.endswith("map")
                if mapped:
                    donor = parents[1 - j].model
                    align_predictor(model, donor, pairs(model, donor, windows, batches, seed))
                    torch.save(
                        dict(tasks=list(ds), model=model.state_dict(), bias=parent.bias, kind=kind),
                        ROOT / f"init-{kind}-{seed}.pt",
                    )
                print(json.dumps(dict(seed=seed, kind=kind, aligned=mapped)), flush=True)
                fit(
                    seed,
                    kind,
                    parent,
                    reference,
                    batches,
                    windows,
                    views,
                    first,
                    mem,
                    lesson,
                    model=model,
                    directory=ROOT,
                    check_start=not mapped,
                )


class Candidate(Parent):
    def __init__(self, seed, kind, ds, *, initial=False):
        prefix = "init-" if initial else ""
        state = load(ROOT / f"{prefix}{kind}-{seed}.pt")
        assert kind in KINDS and state["kind"] == kind and list(ds) == state["tasks"]
        self.needs_prior = kind.startswith("large")
        self.model = CoAdapt(len(ds), self.needs_prior, False).cuda()
        self.model.load_state_dict(state["model"])
        self.model.eval().requires_grad_(False)
        self.index = {k: i for i, k in enumerate(ds)}
        self.bias = state["bias"]


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    main(Path(sys.argv[1]))
