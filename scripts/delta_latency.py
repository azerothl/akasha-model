"""Measure live semantic encoding and snapshot updates, including CPU readback."""

import json
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import components, partitions
from compact_bench import pack_cases
from compact_fit import encode
from delta_fit import heads, student
from delta_official import graph_fn
from delta_risk import BLIND
from event_bench import event_stage
from history_cases import AUTH, FIELDS
from history_fit import DEST, inputs, memory
from horizon_official import build
from latent_fit import load
from latent_latency import Replay, prepare
from plan_cases import cases
from regret_bench import graphs
from semantic_data import VIEWS
from suffix_fit import restore
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from akasha_model.case_world import PLANS
from akasha_model.delta_memory import SnapshotEncoder
from akasha_model.event_log import EventLog, Observation
from akasha_model.history_fusion import pack_trigrams, trigrams


class LocalEncoder:
    """Single CUDA stream. Clone results because replay overwrites graph outputs."""

    def __init__(self):
        path = "runs/latent/e5"
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(path, local_files_only=True, attn_implementation="eager")
            .cuda()
            .eval()
        )
        self.graphs = {}

    def forward(self, b):
        mask = b["attention_mask"][..., None]
        # Pass an additive 4-D mask to keep scalar construction on device during capture.
        additive = torch.zeros_like(b["attention_mask"], dtype=self.model.dtype)
        additive.masked_fill_(b["attention_mask"] == 0, torch.finfo(self.model.dtype).min)
        h = self.model(**dict(b, attention_mask=additive[:, None, None, :])).last_hidden_state
        return F.normalize((h * mask).sum(1) / mask.sum(1), dim=1)

    def __call__(self, texts, width):
        x = self.tok(
            ["query: " + s for s in texts],
            padding="max_length",
            max_length=width,
            truncation=True,
            return_tensors="pt",
        ).to("cuda")
        key = (len(texts), width)
        if key not in self.graphs:
            ref = self.model(**x).last_hidden_state
            mask = x.attention_mask[..., None]
            expected = F.normalize((ref * mask).sum(1) / mask.sum(1), dim=1)
            torch.testing.assert_close(self.forward(x), expected)
            self.graphs[key] = Replay(self.forward, dict(x))
        g = self.graphs[key]
        for k, t in g.static.items():
            t.copy_(x[k])
        g.graph.replay()
        return g.output.clone()


def report(name, times, **metrics):
    print(
        json.dumps(
            dict(
                name=name,
                ms={k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()},
                **metrics,
            )
        ),
        flush=True,
    )


def official(folder, e5):
    seed = 17
    ds, packed = prepare(folder)
    rows = partitions(folder)["test"]
    vec, ids = load(DEST / "test.pt")
    v, m, _, old, _ = components(seed)
    mem = memory(seed, ds)
    suffix = restore(seed, ds)
    readers = heads(seed, ds)
    students = {"old": student(seed, "old"), "decision": student(seed, "decision")}
    calls = {}
    arms = ("v0", "plain", "decision", "packed")
    page = torch.empty_like(ids[:1], device="cpu", pin_memory=True)
    view = page[0].numpy()
    device = torch.empty_like(ids[:1])
    for t, d in ds.items():
        b = next(b for task, b in packed if task == t)
        for a in arms[:-1]:
            if a == "v0":
                fn = build(a, v, m, d, old["weight"], None)
                sample = b
            else:
                fn = graph_fn(a, d, suffix[t], old["weight"], m, readers[t], mem, students)
                sample = dict(b, vec=vec[:1]) if a == "plain" else dict(b, grams=ids[:1])
            calls[t, a] = Replay(fn, sample)
    times = {a: [] for a in arms}
    diffs = 0
    for i in range(-32, len(rows)):
        t, b = packed[i]
        for j in range(len(arms)):
            a = arms[(i + j) % len(arms)]
            start = perf_counter()
            if a == "plain":
                x = e5(inputs([rows[i]]), 160)
                out = calls[t, a](dict(b, vec=x[None]))
            elif a == "packed":
                pack_trigrams(inputs([rows[i]]), view)
                # Replay returns on the host before the staging page is reused.
                tokens = device.copy_(page, non_blocking=True)
                out = calls[t, "decision"](dict(b, grams=tokens))
            elif a == "decision":
                tokens = torch.tensor([[trigrams(s) for s in inputs([rows[i]])]], device="cuda")
                out = calls[t, a](dict(b, grams=tokens))
            else:
                out = calls[t, a](b)
            elapsed = 1000 * (perf_counter() - start)
            if i >= 0:
                times[a].append(elapsed)
                if a == "plain":
                    cached = calls[t, a](dict(b, vec=vec[i : i + 1]))
                    diffs += int(not torch.equal(cached[:, :5], out[:, :5]))
                elif a in ("decision", "packed"):
                    assert torch.equal(tokens, ids[i : i + 1])
    report("official", times, differences=diffs)


def streams():
    rng = random.Random(822)
    data = []
    for length in (8, 16, 32):
        for run in range(10):
            state = [rng.randrange(2) for _ in FIELDS]
            log = EventLog(AUTH)
            for i, f in enumerate(FIELDS):
                log.append(Observation(f, "registry", 0, VIEWS[0][i * 2 + state[i]]))
            for step in range(length):
                if step:
                    i = rng.randrange(3)
                    state[i] ^= 1
                    text = rng.choice([VIEWS[0], *BLIND])[2 * i + state[i]]
                    log.append(Observation(FIELDS[i], "review", step, text))
                data.append((log.resolve(step), tuple(state), step, length, run))
    return data


def history(e5):
    _, m, _, _, tasks = components(17)
    mem = memory(17, tasks)
    plans = torch.tensor(PLANS, device="cuda")
    data = streams()
    template = cases(("order",), 111, 1)[0][0]
    rows = [
        dict(template, context={"utterance": "order. " + " / ".join(snapshot.values())})
        for snapshot, *_ in data
    ]
    ids = encode(rows)
    flags = torch.tensor([bits for _, bits, *_ in data], device="cuda")
    packed = [b for _, b, _ in pack_cases(rows, ids, ids, flags)]
    sample = dict(packed[0], events=torch.zeros(1, 3, 3, 384, device="cuda"))
    plan = graphs(mem, m, plans, sample, False, stage_fn=event_stage)
    net = student(17, "decision")
    encoders = {
        n: Replay(
            lambda b: net(b["tokens"]),
            {"tokens": torch.ones(n, 64, dtype=torch.long, device="cuda")},
        )
        for n in (1, 3)
    }

    def native(texts):
        g = encoders[len(texts)]
        g.static["tokens"].copy_(torch.tensor([trigrams(t, 64) for t in texts], device="cuda"))
        g.graph.replay()
        return g.output.clone()

    for name, embed in (("e5", lambda texts: e5(texts, 32)), ("decision", native)):
        times = {"full": [], "incremental": []}
        differences = 0
        largest = 0.0
        for i in range(len(data)):
            snapshot, _, step, length, run = data[i]
            if step == 0:
                cache = SnapshotEncoder(embed)
            output = {}
            vectors = {}
            for j in range(2):
                mode = ("full", "incremental")[(i + j) % 2]
                start = perf_counter()
                if mode == "full":
                    x = embed(list(snapshot.values()))
                else:
                    x = torch.stack(list(cache.update(snapshot).values()))
                events = torch.stack((x, torch.zeros_like(x), x), 1)[None]
                output[mode] = plan(dict(packed[i], events=events), False)
                elapsed = 1000 * (perf_counter() - start)
                vectors[mode] = x
                if run > 0 and step > 0:
                    times[mode].append(elapsed)
            if run > 0 and step > 0:
                differences += int(output["full"] != output["incremental"])
                largest = max(
                    largest, float((vectors["full"] - vectors["incremental"]).abs().max())
                )
        report(name, times, n=len(times["full"]), differences=differences, max_error=largest)


@torch.inference_mode()
def main(folder):
    e5 = LocalEncoder()
    official(folder, e5)
    history(e5)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
