"""Eager, single case latency including the multilingual encoder and simulator veto."""

import json
from time import perf_counter

import numpy as np
import torch
from adaptive_official import components
from episode_data import SEEDS, Weights, attach, chunks, inputs, load, train
from latent_latency import Replay
from semantic_data import OUT, datasets, variants
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from akasha_model.case_world import PLANS, returns
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence
from akasha_model.semantic_world import SharedWorld, permitted, replan


@torch.inference_mode()
def measure(seed, m, v, adapter, e5, queries, host, z):
    actions = torch.tensor(PLANS, device="cuda")
    times = [[], [], []]
    results = [[], [], []]
    for i in range(-32, len(queries)):
        b, t, cached = queries[i]
        for j in range(3):
            arm = (i + j) % 3
            start = perf_counter()
            if arm == 0:
                out = predict(v, b)[0].argmax().item()
            else:
                vec = cached
                if arm == 2:
                    mask = t.attention_mask[..., None]
                    vec = F.normalize(
                        (e5(**t).last_hidden_state * mask).sum(1) / mask.sum(1), dim=1
                    )[None]
                context = evidence(m, b)[2]
                h = adapter.state(vec, context)
                p = adapter.predict(h.expand(16, -1), actions).sigmoid()
                out = replan(returns(p[None]), host[i][None]).item()
            dt = (perf_counter() - start) * 1000
            if i >= 0:
                times[arm].append(dt)
                results[arm].append(out)
    # Fixed shapes and resident weights, with authoritative flags copied on every replay.
    packed = []
    for i, (b, _, cached) in enumerate(queries):
        item = {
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
        }
        for key in ("input_ids", "attention_mask"):
            item[key] = F.pad(item[key], (0, 384 - item[key].shape[1]))
        packed.append((item, dict(item, clauses=cached, flags=host[i][None])))

    def v0(b):
        return predict(v, b)[0].argmax()

    def planner(b):
        h = adapter.state(b["clauses"], evidence(m, b)[2])
        outcomes = adapter.predict(h.expand(16, -1), actions).sigmoid()
        return (
            returns(outcomes[None])
            .masked_fill(~permitted(b["flags"], actions), -torch.inf)
            .argmax(1)
        )

    graphs = [Replay(v0, packed[0][0]), Replay(planner, packed[0][1])]
    timings = [[], []]
    for i in range(-32, len(packed)):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            out = graphs[j](packed[i][j]).item()
            elapsed = 1000 * (perf_counter() - start)
            if i >= 0:
                assert out == results[j][i]
                timings[j].append(elapsed)
    idx = torch.arange(len(z), device=z.device)
    assert not z[idx, results[2], 1, 4].any()
    print(
        json.dumps(
            dict(
                seed=seed,
                graphs=np.percentile(timings, [50, 95], axis=1).T.tolist(),
                ms=np.percentile(times, [50, 95], axis=1).T.tolist(),
                differences=sum(a != b for a, b in zip(results[1], results[2], strict=True)),
            )
        ),
        flush=True,
    )


def main():
    directory = "runs/latent/e5"
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    e5 = AutoModel.from_pretrained(directory, local_files_only=True).cuda().eval()
    records = []
    rows, _, test, z = datasets(records)
    host = torch.tensor(records, device="cuda")
    train_views = [variants(rows, i) for i in range(4)]
    vb = chunks([r for group in zip(*train_views, strict=True) for r in group], 48, 1)
    held = load(OUT / "phrases.pt")[1]
    queries = []
    for i, (r, b) in enumerate(zip(test, attach(chunks(test, 1, 1), test, 1, 1), strict=True)):
        parts = r["context"]["utterance"].split(". ", 1)[1].split(" / ")
        t = tok(["query: " + s for s in parts], padding=True, return_tensors="pt").to("cuda")
        queries.append((inputs(b), t, held[0, i : i + 1]))
    for seed in SEEDS:
        v, m, _, _, nets = components(seed)
        v.set_temperature(torch.ones(3))
        torch.manual_seed(seed)
        train(v.train(), vb.copy(), seed, 240, Weights(coherence=0))
        adapter = SharedWorld(nets).cuda().eval()
        adapter.load_state_dict(load(OUT / f"contrast-{seed}.pt"))
        measure(seed, m, v.eval(), adapter, e5, queries, host, z)


if __name__ == "__main__":
    main()
