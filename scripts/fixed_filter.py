"""Latency ablation with one CUDA replay and one host readback."""

import torch

from akasha_model.robust import features
from akasha_model.shared import PreparedShared


class FixedFilter(PreparedShared):
    @torch.inference_mode()
    def __init__(self, model, questions, groups, *, canonical_choice=True, graph=True):
        if not graph:
            raise ValueError("fixed filter requires replay")
        super().__init__(model, questions, groups, canonical_choice=canonical_choice)
        if self.device.type != "cuda":
            raise ValueError("CUDA required for fixed replay")
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._combined()
            stream.synchronize()
            self.replay = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.replay, stream=stream):
                self.result = self._combined()

    def _combined(self):
        meta = self._start()
        return torch.cat((self._finish(1).flatten(), meta[4:5]))

    @torch.inference_mode()
    def predict(self, state):
        with self.schema.lock:
            self.schema.ids.copy_(self.schema.pack(state), non_blocking=True)
            self.ids.copy_(features(state, bind=True), non_blocking=True)
            self.replay.replay()
            result = self.result.cpu()
            if not torch.isfinite(result).all():
                raise FloatingPointError("nonfinite decision")
            return result[:-1].reshape(self.fields, -1), 1, result[-1].item()


@torch.inference_mode()
def audit(folder):
    import json

    import numpy as np
    from concept_warm import ROOT
    from continuous_latency import schema
    from route_audit import views
    from scale_audit import downstream
    from scale_fit import SEEDS, SIZES, base, chunks, read

    from akasha_model.concept import Concept
    from akasha_model.hybrid_bench import assess, dossier, paired

    test = read(folder)[-1]
    batches = chunks(test, 8, 1)
    workflows = np.array([r["workflow"] for r in test])
    cases = [dossier(i) for i in range(24000, 24512)]
    strings = [views(c) for c in cases]
    deltas = {size: [] for size in SIZES}
    for seed in SEEDS:
        cache = torch.load(ROOT / f"official-v0-{seed}.pt", map_location="cpu", weights_only=True)
        baseline = (cache["p"].argmax(-1) == cache["label"])[100:].numpy()
        for size in SIZES:
            m = Concept(base()).cuda().eval()
            m.load_state_dict(
                torch.load(ROOT / f"model-{size}-{seed}.pt", weights_only=True, map_location="cuda")
            )
            hits = []
            for b in batches:
                x, c = m.encode_context(b)
                logits = m.exit_logits(b, x, c, 1)
                hits.append((logits.argmax(-1) == b["label"]).reshape(-1, 5))
            correct = torch.cat(hits).cpu().numpy()
            deltas[size].append(correct.all(1).astype(float) - baseline.all(1))
            delta = {
                w: correct[workflows == w].mean() - baseline[workflows == w].mean()
                for w in set(workflows)
            }
            reader = FixedFilter(downstream(size, seed, concept=True), schema(), [list("0123")])
            gate = {}
            for tag in strings[0]:
                rows = [
                    assess(c, reader.predict(s[tag])[0])
                    for c, s in zip(cases, strings, strict=True)
                ]
                gate[tag] = [sum(x[k] for x in rows) for k in ("false_ready", "ready", "exact")]
            print(json.dumps(dict(seed=seed, size=size, workflow=delta, gate=gate)), flush=True)
    for size, delta in deltas.items():
        print(json.dumps(dict(volume=size, delta=paired(np.mean(delta, 0)))))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path, required=True)
    audit(parser.parse_args().official)
