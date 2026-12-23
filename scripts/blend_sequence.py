"""Learn roles in a full observed thread from hidden-speaker hotel conversations."""

import json
import random

import numpy as np
import torch
from blend_data import ROOT
from blend_roles import dialogues
from bridge_data import ROOT as PREVIOUS
from bridge_language import chat_key, load_language
from bridge_speakers import SourceSelector, audit, conversations, thread_tokens
from torch import nn
from torch.nn import functional as F

from akasha_model.dialogue import ROLES, Dialogue, turn_features
from akasha_model.turns import BINS, Speaker, indices


class Roles(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.EmbeddingBag(BINS + 1, 32, mode="mean")
        self.sequence = nn.GRU(32 + 18, 40, batch_first=True, bidirectional=True)
        self.out = nn.Linear(80, 2)

    def forward(self, ids, offsets, cues, lengths):
        v = torch.cat([self.words(ids, offsets), cues], 1)
        padded = nn.utils.rnn.pad_sequence(v.split(lengths), batch_first=True)
        packed = nn.utils.rnn.pack_padded_sequence(
            padded, lengths, batch_first=True, enforce_sorted=False
        )
        last, _ = self.sequence(packed)
        z, _ = nn.utils.rnn.pad_packed_sequence(last, batch_first=True)
        return self.out(torch.cat([row[:n] for row, n in zip(z, lengths, strict=True)]))


def encode(msgs):
    return [(indices(m["text"]), turn_features(msgs, i)) for i, m in enumerate(msgs)]


def batch(threads):
    bags, cues = zip(*(m for t in threads for m in t), strict=True)
    offsets = np.cumsum([0] + [len(b) for b in bags[:-1]])
    return (
        torch.tensor([i for bag in bags for i in bag], dtype=torch.long, device="cuda"),
        torch.as_tensor(offsets, device="cuda", dtype=torch.long),
        torch.as_tensor(np.asarray(cues), device="cuda", dtype=torch.float32),
        [len(t) for t in threads],
    )


def fit(rows):
    torch.manual_seed(17)
    model = Roles().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    items = []
    for r in rows:
        msgs = r["context"]["thread"]
        items.append((encode(msgs), [ROLES.index(m["role"]) for m in msgs]))
    rng = random.Random(17)
    for _ in range(10):
        rng.shuffle(items)
        for i in range(0, len(items), 48):
            xs, ys = zip(*items[i : i + 48], strict=True)
            truth = torch.tensor([v for t in ys for v in t], device="cuda")
            opt.zero_grad()
            logits = model(*batch(xs))
            loss = F.cross_entropy(logits, truth)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
    assert torch.isfinite(loss)
    torch.save(model.state_dict(), ROOT / "roles.pt")
    return model.eval().requires_grad_(False)


class Cached:
    def __init__(self, model, rows):
        self.by_text = {}
        for i in range(0, len(rows), 64):
            texts = [
                [dict(text=m["text"]) for m in r["context"]["thread"]] for r in rows[i : i + 64]
            ]
            pred = model(*batch([encode(t) for t in texts])).argmax(1).tolist()
            for t in texts:
                self.by_text[tuple(m["text"] for m in t)] = pred[: len(t)]
                pred = pred[len(t) :]
            assert not pred

    def resolve(self, messages):
        ordered = sorted(messages, key=lambda m: m["timestamp"])
        roles = self.by_text[tuple(m["text"] for m in ordered)]
        return [dict(m, role=ROLES[i]) for m, i in zip(ordered, roles, strict=True)]


def main():
    hotel = list(conversations("hotels"))
    seen = {chat_key(r) for r in hotel}
    model = fit(hotel)
    paired = load_language().dialogue
    with np.load(PREVIOUS / "speaker.npz", allow_pickle=False) as p:
        adapted = Dialogue(Speaker(p["speaker"]), p["start"], p["step"])
        gate = Speaker(p["gate"])
    for k in ("flights", "restaurants"):
        data = []
        for r in dialogues(k):
            key = chat_key(r)
            if key not in seen:
                data.append(r)
                seen.add(key)
        cache = Cached(model, data)
        uses = sum(gate.confidence(thread_tokens(r["context"]["thread"])) >= 0.5 for r in data)
        for name, branch in (("original", adapted), ("sequence", cache)):
            result = audit(SourceSelector(paired, branch, gate), data)
            print(json.dumps(dict(source=k, arm=name, routed=int(uses), **result)), flush=True)


if __name__ == "__main__":
    main()
