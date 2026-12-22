"""Frozen semantic benchmarks with the old confidence diagnostic for comparison."""

import torch
from adaptive_official import SEEDS, components
from cascade_fit import restore_student
from delta_fit import student
from event_data import probes
from history_fit import memory
from history_latency import transfer
from regret_bench import views


@torch.inference_mode()
def main():
    groups = [*views(), *probes()]
    for seed in SEEDS:
        _, m, _, _, ds = components(seed)
        mem = memory(seed, ds)
        for k in ("decision", "context", "temporal"):
            net = student(seed, k) if k == "decision" else restore_student(seed, k)
            transfer(groups, m, mem, net, f"{k}-{seed}")


if __name__ == "__main__":
    main()
