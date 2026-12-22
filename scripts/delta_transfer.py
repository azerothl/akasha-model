"""Check decision distillation on the same nine plan views and relation probes."""

import torch
from adaptive_official import SEEDS, components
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
        for kind in ("old", "control", "decision"):
            transfer(groups, m, mem, student(seed, kind), f"{kind}-{seed}")


if __name__ == "__main__":
    main()
