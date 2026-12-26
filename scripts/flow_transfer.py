"""Frozen encoder transfer, beam decoding and two resolver protocols."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components
from branch_official import Branch
from event_data import probes
from flow_fit import KINDS, ROOT, Candidate
from history_fit import memory
from history_latency import transfer as plans
from jointcast_fit import Candidate as Parent
from regret_bench import views
from relay_transfer import main as transfer
from repair_memory import main as shared
from scaleup_fit import trained


def students(seed, ds):
    for name in ("time", "joint"):
        yield name, Parent(seed, name, ds).model
    for name in KINDS:
        yield name, Candidate(seed, name, ds).model


def models(seed, ds):
    for name, model in students(seed, ds):
        yield name, model.net.encoder, model


def encoders(seed, tasks):
    yield "scale", trained(seed, "scale")
    for name, encoder, _ in models(seed, sorted(tasks)):
        yield name, encoder


@torch.no_grad()
def intrinsic():
    groups = [*views(), *probes()]
    for seed in SEEDS:
        _, m, _, _, tasks = components(seed)
        ds = sorted(tasks)
        teacher = Branch().students(seed, ds)["candidates"]["fix"].base
        mem = memory(seed, tasks)
        key = f"scale_native-{seed}"
        enc = {key: teacher.encoder}
        resolvers = {key: teacher.head.resolve}
        for name, model in students(seed, ds):
            key = f"{name}_native-{seed}"
            enc[key] = model.net.encoder
            resolvers[key] = model.net.head.resolve
        plans(groups, m, mem, enc, None, resolvers=resolvers)


if __name__ == "__main__":
    if "--native" in sys.argv:
        intrinsic()
    elif "--memory" in sys.argv:
        shared(extended=True, model_factory=encoders)
    else:
        transfer(Path(sys.argv[1]), models, ROOT)
