"""CUDA graph and eager wall time for the same prepacked official dossiers."""

import json
import sys
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from coherent_fit import attach, base, chunks, read, source_model
from latent_fit import PREVIOUS, load
from latent_prepare import OUT, SEEDS, inputs

from akasha_model.coherent import JointDecoder, error_risk, signature
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import Interactions, evidence, predict_tuple
from akasha_model.selective import confidence


class Replay:
    """One CUDA graph for one known schema, including the final decoder."""

    def __init__(self, fn, b):
        # Captured kernels depend on the addresses of tensors held by the closure.
        self._owner = fn
        self.lock = Lock()
        self.static = {k: v.clone() for k, v in b.items()}
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                fn(self.static)
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = fn(self.static)

    def __call__(self, b):
        with self.lock:
            for k, v in self.static.items():
                if v.shape != b[k].shape or v.dtype != b[k].dtype:
                    raise ValueError(f"unexpected tensor for {k}")
                v.copy_(b[k])
            self.graph.replay()
            return self.output.cpu()


def make(name, v, m, d, cfg, net):
    def forward(b):
        if name == "v0":
            p = predict(v, b).softmax(-1)[None]
            y = p.argmax(-1)
            risk = 1 - confidence(p)
        else:
            if name in ("joint", "shared"):
                p = m.filter(b)[0].softmax(-1)[None] if name == "joint" else evidence(m, b)[0]
                y, mass = d.decode(d.scores(p), cfg["weight"])
            else:
                p, z, c = evidence(m, b)
                y, mass = predict_tuple(d, p, net(p, z, c), cfg["weight"], cfg["scale"])
            risk = error_risk(mass, cfg["params"])
        return torch.cat([y.flatten().float(), risk.flatten()])

    return forward


@torch.inference_mode()
def measure(seed, decoders, packed):
    v = base().cuda().eval()
    v.load_state_dict(load(OUT / f"v0-{seed}.pt"))
    m = source_model(seed)
    nets = {}
    fns = {}
    cfgs = dict(
        v0=None, joint=load(PREVIOUS / f"decoder-{seed}.pt"), latent=load(OUT / f"latent-{seed}.pt")
    )
    cfgs["shared"] = cfgs["joint"]
    for task, d in decoders.items():
        b = next(b for k, b in packed if k == task)
        nets[task] = Interactions().cuda().eval()
        nets[task].load_state_dict(cfgs["latent"]["models"][task])
        fns[task] = {}
        for name, cfg in cfgs.items():
            fn = make(name, v, m, d, cfg, nets[task])
            fns[task][name] = fn
            fns[task][name + "_graph"] = Replay(fn, b)
    names = list(next(iter(fns.values())))
    times = {name: [] for name in names}
    worst = 0.0
    for i in range(-32, len(packed)):
        task, b = packed[i]
        j = i % len(names)
        outputs = {}
        for name in names[j:] + names[:j]:
            t = perf_counter()
            outputs[name] = fns[task][name](b).cpu()
            if i >= 0:
                times[name].append((perf_counter() - t) * 1000)
        torch.testing.assert_close(outputs["joint"], outputs["shared_graph"], rtol=1e-5, atol=1e-5)
        for name in cfgs:
            a, b_out = outputs[name], outputs[name + "_graph"]
            torch.testing.assert_close(a, b_out, rtol=1e-5, atol=1e-5)
            worst = max(worst, float((a - b_out).abs().max()))
    return dict(
        seed=seed,
        bench="official",
        error=worst,
        ms={k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()},
    )


def prepare(folder):
    train, _, _, rows = read(folder)
    decoders = {
        k: JointDecoder([r for r in train if r["workflow"] == k], "cuda")
        for k in sorted({r["workflow"] for r in train})
    }
    batches = attach(chunks(rows, 1, 1), rows, 1, 1)
    packed = []
    for r, b in zip(rows, batches, strict=True):
        task = r["workflow"]
        assert signature(r) == decoders[task].schema
        b = inputs(b)
        for k in ("input_ids", "attention_mask"):
            b[k] = torch.nn.functional.pad(b[k], (0, 384 - b[k].shape[1]))
        packed.append(
            (
                task,
                {
                    k: b[k]
                    for k in (
                        "input_ids",
                        "attention_mask",
                        "marker_pos",
                        "marker_mask",
                        "option_ends",
                        "qtype",
                        "features",
                        "keys",
                        "source",
                        "links",
                    )
                },
            )
        )
    return decoders, packed


def main(folder):
    decoders, packed = prepare(folder)
    for seed in SEEDS:
        print(json.dumps(measure(seed, decoders, packed)), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
