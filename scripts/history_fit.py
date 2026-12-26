"""Distill from training contexts only. Fine-tune residual heads on frozen suffix scores."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from episode_audit import tuple_index
from event_data import BANK, RELATIONS
from event_fit import model as event_model
from latent_fit import OUT, load
from suffix_fit import restore
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer
from utility_fit import corpus

from akasha_model.history_fusion import Fusion, NativeStudent, readout, trigrams

DEST = Path("runs/history")
ARMS = ("plain", "fusion", "native")


def segments(row):
    c = row["context"]
    if "thread" in c:
        messages = [m["text"] for m in c["thread"]]
        values = [messages[0], {k: v for k, v in c.items() if k != "thread"}, messages[-1]]
    elif "invoice" in c:
        values = [
            c["purchase_order"],
            [c.get("delivery"), c.get("vendor_history")],
            [c["invoice"], c.get("payment")],
        ]
    elif "alert" in c:
        values = [c.get("history"), [c.get("principal"), c.get("context")], c["alert"]]
    else:
        values = [c["task"], [c["agent"], c.get("constraints")], c["trace_summary"]]
    return [
        v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True)
        for v in values
    ]


def inputs(rows):
    return [s for row in rows for s in segments(row)]


@torch.no_grad()
def prepare(parts, splits=("train", "cal", "risk", "test")):
    path = "runs/latent/e5"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    teacher = AutoModel.from_pretrained(path, local_files_only=True).cuda().eval()

    def embed(texts):
        chunks = []
        for i in range(0, len(texts), 32):
            t = tok(
                ["query: " + s for s in texts[i : i + 32]],
                padding=True,
                truncation=True,
                max_length=160,
                return_tensors="pt",
            ).to("cuda")
            mask = t.attention_mask[..., None]
            h = teacher(**t).last_hidden_state
            chunks.append(F.normalize((h * mask).sum(1) / mask.sum(1), dim=1))
        return torch.cat(chunks)

    for k in splits:
        texts = inputs(parts[k])
        vec = embed(texts).reshape(-1, 3, 384)
        ids = torch.tensor([trigrams(t) for t in texts], device="cuda").reshape(-1, 3, 384)
        torch.save((vec, ids), DEST / f"{k}.pt")
        print(k, len(texts), flush=True)
    if "train" not in splits:
        return
    phrases, spans, conflicts = corpus()
    texts = phrases + spans + conflicts + [s for group in BANK + RELATIONS for s in group]
    torch.save(
        (embed(texts), torch.tensor([trigrams(s, 64) for s in texts], device="cuda")),
        DEST / "phrases.pt",
    )


def student(seed):
    torch.manual_seed(seed)
    net = NativeStudent().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, fused=True)
    v, x = load(DEST / "train.pt")
    a, b = load(DEST / "phrases.pt")
    v, x = v.flatten(0, 1), x.flatten(0, 1)
    for _ in range(600):
        i = torch.randint(len(x), (64,), device="cuda")
        j = torch.randint(len(b), (128,), device="cuda")
        pred = torch.cat((net(x[i]), net(b[j])))
        target = torch.cat((v[i], a[j]))
        loss = (
            1
            - (pred * target).sum(1).mean()
            + 0.1 * F.cross_entropy(pred @ target.T / 0.04, torch.arange(len(pred), device="cuda"))
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval().requires_grad_(False)
    torch.save(net.state_dict(), DEST / f"student-{seed}.pt")
    return net


def features(arm, mem, native, vec, ids):
    if arm == "plain":
        return torch.cat((vec.mean(1), vec[:, 2] - vec[:, 0]), 1)
    return readout(mem, native(ids) if arm == "native" else vec)


def memory(seed, ds):
    mem = event_model(ds)
    mem.load_state_dict(load(Path("runs/orders") / f"events-{seed}.pt"))
    return mem.eval().requires_grad_(False)


def main(folder):
    DEST.mkdir(exist_ok=True, parents=True)
    parts = partitions(folder)
    ds = decoders(parts["train"])
    prepare(parts)
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        suffix = restore(seed, ds)
        mem = memory(seed, ds)
        native = student(seed)
        data = {}
        with torch.no_grad():
            for k in ("train", "cal"):
                state = load(OUT / f"{k}-{seed}.pt")
                vec, ids = load(DEST / f"{k}.pt")
                feats = {arm: features(arm, mem, native, vec, ids) for arm in ARMS}
                for task, d in ds.items():
                    rows = parts[k]
                    ix = [i for i, r in enumerate(rows) if r["workflow"] == task]
                    y = torch.tensor(
                        [[q["label"] for q in rows[i]["questions"]] for i in ix], device="cuda"
                    )
                    p, z, c = [state[n][ix] for n in ("p", "z", "c")]
                    prior = suffix[task](p, z, c, d.scores(p) + old["weight"] * d.bias)
                    for arm in ARMS:
                        data[k, task, arm] = (feats[arm][ix], prior, tuple_index(y, d.options))
        for task, d in ds.items():
            for arm in ARMS:
                x, prior, y = data["train", task, arm]
                torch.manual_seed(seed)
                net = Fusion(d.options, x.shape[1]).cuda()
                net.mean.copy_(x.mean(0))
                net.std.copy_(x.std(0).clamp_min(0.01))
                opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=True)
                for _ in range(100):
                    i = torch.randint(len(x), (48,), device="cuda")
                    score = net(x[i], prior[i])
                    loss = F.cross_entropy(score, y[i]) + 0.03 * (score - prior[i]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    x, prior, y = data["cal", task, arm]
                    delta = net(x, prior) - prior
                    net.scale.fill_(
                        min(
                            (0.0, 0.125, 0.25, 0.5, 1.0),
                            key=lambda a: float(F.cross_entropy(prior + a * delta, y)),
                        )
                    )
                torch.save(net.state_dict(), DEST / f"{arm}-{task}-{seed}.pt")
                print(seed, task, arm, float(net.scale), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
