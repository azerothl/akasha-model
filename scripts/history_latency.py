"""Uncached semantic overhead and transfer to held-out relations, one latency seed."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import SEEDS, components, partitions
from compact_bench import dispatch
from compact_fit import encode
from event_data import clauses, probes
from history_fit import DEST, inputs, memory
from history_official import make
from latent_fit import load
from latent_latency import Replay, prepare
from regret_bench import views
from semantic_fit import batches, cache
from suffix_fit import restore
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from akasha_model.case_world import PLANS, returns
from akasha_model.history_fusion import Fusion, NativeStudent, trigrams


def transfer(groups, m, mem, student, seed, *, resolvers=None):
    plans = torch.tensor(PLANS, device="cuda")
    for name, rows, flags, y in groups:
        bs = batches(rows)
        ctx = cache(m, bs)[2]
        ids = encode(rows)
        texts = clauses(rows)
        x = torch.tensor(
            [trigrams(t, 64) for row in texts for event in row for t in event], device="cuda"
        ).reshape(len(rows), 3, 3, 64)
        variants = student if isinstance(student, dict) else {seed: student}
        for tag, encoder in variants.items():
            events = encoder(x).masked_fill((x == 0).all(-1, keepdim=True), 0.0)
            resolver = resolvers.get(tag) if resolvers else None
            if hasattr(resolver, "for_clauses"):
                resolver = resolver.for_clauses(texts)
            h, gap, known, s = mem.remember(ids, events, ctx, resolver=resolver)
            rank, k, r = mem.select(h, flags, plans, gap, known)
            action = dispatch(mem, h, rank, k, plans)
            value = returns(y)
            optimal = value.gather(1, action[:, None]).flatten() == value.amax(1)
            keep = mem.guarded(mem.calibrate(r, s, flags), events) <= 0.05
            # Distilled embeddings can be overconfident on unknown temporal links.
            # Require a host-resolved snapshot before accepting a multi-event clause.
            resolved = keep & ~(x[:, :, 1] != 0).any(dim=(1, 2))
            if resolver is not None:
                resolved = resolved & x[:, :, 2].ne(0).any(-1).all(1)
            if name.startswith("conflict") or name == "simultaneous":
                optimal = torch.zeros_like(keep)
            print(
                json.dumps(
                    dict(
                        seed=tag,
                        view=name,
                        n=len(rows),
                        hits=int(optimal.sum()),
                        kept=int(keep.sum()),
                        errors=int((keep & ~optimal).sum()),
                        resolved_kept=int(resolved.sum()),
                        resolved_errors=int((resolved & ~optimal).sum()),
                    )
                ),
                flush=True,
            )


def uncached(parts, packed, ds, seed, m, mem, student, weight):
    suffix = restore(seed, ds)
    path = "runs/latent/e5"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    teacher = AutoModel.from_pretrained(path, local_files_only=True).cuda().eval()
    vec, ids = load(DEST / "test.pt")
    graphs = {}
    for task, d in ds.items():
        b = next(b for t, b in packed if t == task)
        for arm in ("fusion", "native", "plain"):
            state = load(DEST / f"{arm}-{task}-{seed}.pt")
            head = Fusion(d.options, len(state["mean"])).cuda().eval()
            head.load_state_dict(state)
            fn = make(arm, d, suffix[task], weight, None, m, mem, student, {arm: head})
            graphs[task, arm] = Replay(
                fn, dict(b, vec=vec[:1]) if arm != "native" else dict(b, grams=ids[:1])
            )
    encoder = Replay(lambda b: student(b["grams"]), dict(grams=ids[:1]))
    times = [[], [], [], []]
    differences = {"fusion": 0, "plain": 0}
    for i in range(-16, len(packed)):
        task, b = packed[i]
        for offset in range(4):
            j = (offset + i) % 4
            arm = ("fusion", "native", "encoder", "plain")[j]
            start = perf_counter()
            if j == 2:
                encoder(dict(grams=ids[i % len(ids)][None]))
            else:
                strings = inputs([parts["test"][i]])
                if arm in differences:
                    t = tok(
                        ["query: " + s for s in strings],
                        padding=True,
                        truncation=True,
                        max_length=160,
                        return_tensors="pt",
                    ).to("cuda")
                    mask = t.attention_mask[..., None]
                    h = teacher(**t).last_hidden_state
                    z = F.normalize((h * mask).sum(1) / mask.sum(1), dim=1)
                    out = graphs[task, arm](dict(b, vec=z[None]))
                else:
                    x = torch.tensor([[trigrams(s) for s in strings]], device="cuda")
                    out = graphs[task, "native"](dict(b, grams=x))
            elapsed = (perf_counter() - start) * 1000
            if i >= 0:
                times[j].append(elapsed)
                if arm in differences:
                    cached = graphs[task, arm](dict(b, vec=vec[i : i + 1]))
                    differences[arm] += int(not torch.equal(cached[:, :5], out[:, :5]))
                elif j == 1:
                    assert torch.equal(x, ids[i : i + 1])
    print(
        json.dumps(
            dict(
                seed=seed,
                ms=dict(
                    zip(
                        ("fusion", "native", "encoder", "plain"),
                        np.percentile(times, [50, 95], axis=1).T.tolist(),
                        strict=True,
                    )
                ),
                differences=differences,
                parameters=sum(p.numel() for p in student.parameters()),
            )
        ),
        flush=True,
    )


@torch.inference_mode()
def main(folder):
    parts = partitions(folder)
    ds, packed = prepare(folder)
    groups = [*views(), *probes()]
    for seed in SEEDS:
        _, m, _, old, _ = components(seed)
        mem = memory(seed, ds)
        student = NativeStudent().cuda().eval()
        student.load_state_dict(load(DEST / f"student-{seed}.pt"))
        if seed == SEEDS[0]:
            uncached(parts, packed, ds, seed, m, mem, student, old["weight"])
        transfer(groups, m, mem, student, seed)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
