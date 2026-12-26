"""Frozen forecasting, process transfer and recall for the two native families."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components
from branch_official import Branch
from coadapt_fit import KINDS, ROOT, Candidate
from event_data import probes
from flow_fit import Candidate as Parent
from history_fit import memory
from history_latency import transfer as plans
from regret_bench import views
from relay_transfer import main as transfer
from repair_memory import main as shared


def students(seed, ds):
    ref = Branch().students(seed, ds)["candidates"]["fix"].base
    yield "fix_t", ref, Parent(seed, "t_mem", ds).model
    compact = Parent(seed, "j_mem", ds).model
    yield "j_rank", compact.net, compact
    for name in KINDS:
        model = Candidate(seed, name, ds).model
        yield name, model.net, model


def models(seed, ds):
    for name, net, model in students(seed, ds):
        yield name, net.encoder, model


def encoders(seed, tasks):
    for name, encoder, _ in models(seed, sorted(tasks)):
        yield name, encoder


@torch.no_grad()
def intrinsic(student_factory=students):
    groups = [*views(), *probes()]
    for seed in SEEDS:
        _, m, _, _, tasks = components(seed)
        mem = memory(seed, tasks)
        enc, resolvers = {}, {}
        for name, net, _ in student_factory(seed, sorted(tasks)):
            key = f"{name}_native-{seed}"
            enc[key] = net.encoder
            resolvers[key] = net.head.resolve
        plans(groups, m, mem, enc, None, resolvers=resolvers)


if __name__ == "__main__":
    if "--native" in sys.argv:
        intrinsic()
    elif "--memory" in sys.argv:
        shared(extended=True, model_factory=encoders)
    else:
        transfer(Path(sys.argv[1]), models, ROOT)
