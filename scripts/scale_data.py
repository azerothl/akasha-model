"""Pinned train-only prefixes and balanced, nested NCM choice samples."""

import random
from pathlib import Path
from urllib.request import urlopen

import ncm_sample as source
import numpy as np

ROOT = Path("runs/scale")
STREAMS = {"tinystories": "bpe_8192", "lm1b": "bert_30522", "owt": "gpt2"}


def fetch():
    source.ROOT = ROOT
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, file in STREAMS.items():
        source.download(
            f"{name}/train_{file}.bin",
            {"tinystories": 24000000, "lm1b": 8000000, "owt": 40000000}[name],
        )
        source.download(f"{name}/train_{file}_offsets.npy", 1048576)
    source.download("tinystories/bpe_vocab_8192.pickle", 95122)
    for file, repo in [
        ("vocab.txt", "google-bert/bert-base-uncased"),
        ("vocab.json", "openai-community/gpt2"),
    ]:
        dst = ROOT / file
        if not dst.exists():
            with urlopen(
                f"https://huggingface.co/{repo}/resolve/main/{file}", timeout=60
            ) as response:
                dst.write_bytes(response.read(2000000))


def vocabulary(name):
    import json
    from hashlib import sha256

    if name == "tinystories":
        return {
            k: v.decode("utf8", "replace")
            for k, v in source.primitives(ROOT / "tinystories/bpe_vocab_8192.pickle").items()
        }
    if name == "lm1b":
        data = (ROOT / "vocab.txt").read_bytes()
        if (
            sha256(data).hexdigest()
            != "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
        ):
            raise ValueError("unexpected BERT vocabulary")
        return {
            i: (v[2:] if v.startswith("##") else " " + v)
            for i, v in enumerate(data.decode().splitlines())
        }
    data = (ROOT / "vocab.json").read_bytes()
    if (
        sha256(data).hexdigest()
        != "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
    ):
        raise ValueError("unexpected GPT vocabulary")
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    remap = {chr(n): n for n in visible}
    remap.update({chr(256 + i): n for i, n in enumerate(n for n in range(256) if n not in visible)})
    return {
        i: bytes(remap[c] for c in v).decode("utf8", "replace") for v, i in json.loads(data).items()
    }


def corpus(name, count, seen):
    import re

    file = ROOT / name / f"train_{STREAMS[name]}"
    ids = np.fromfile(file.with_suffix(".bin"), dtype="<u2")
    raw = Path(str(file) + "_offsets.npy").read_bytes()
    offsets = np.frombuffer(raw[10 + int.from_bytes(raw[8:10], "little") :], dtype="<i8")
    offsets = offsets[offsets <= len(ids)]
    if not (offsets[0] == 0 and (np.diff(offsets) >= 0).all()):
        raise ValueError("invalid offsets")
    vocab = vocabulary(name)
    examples = []
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        text = "".join(vocab[int(x)] for x in ids[a:b][:256])
        text = " ".join(
            text.replace("[CLS]", " ")
            .replace("[SEP]", " ")
            .encode("ascii", "replace")
            .decode()
            .split()
        )
        start = 64
        for match in re.finditer(r"\b[A-Za-z]{2,10}\b", text):
            if match.start() < start:
                continue
            prompt = text[match.start() - 64 : match.start()]
            if prompt in seen:
                continue
            seen.add(prompt)
            examples.append((prompt, match.group()))
            start = match.end() + 64
            if len(examples) == count:
                return examples
    raise ValueError((name, len(examples)))


def samples():
    rng = random.Random(286)
    seen = set()
    rows = []
    for name, n in zip(STREAMS, [40000, 30000, 30000], strict=True):
        pool = corpus(name, n, seen)
        rng.shuffle(pool)
        print(name, len(pool), flush=True)
        small = pool[: n // 5]
        for i, (prompt, word) in enumerate(pool):
            menu = [word]
            segment = small if i < len(small) else pool
            while len(menu) < 4:
                other = rng.choice(segment)[1]
                if other not in menu:
                    menu.append(other)
            rng.shuffle(menu)
            rows.append((i >= n // 5, prompt, menu, menu.index(word)))
    rows.sort(key=lambda r: r[0])
    return rows


def build():
    import torch

    from akasha_model.decision import collate_items
    from akasha_model.hybrid_bench import COLLATOR
    from akasha_model.hybrid_codes import semantic_key
    from akasha_model.robust import features

    rows = samples()
    batches = []
    fixed = None
    for start in range(0, len(rows), 200):
        items = []
        ks = []
        ctx = []
        for _, prompt, menu, label in rows[start : start + 200]:
            q = dict(
                type="choice", instructions="next", options=[w.ljust(10) for w in menu], label=label
            )
            items.append(COLLATOR.encode_question(prompt, q, list(range(4))))
            ks.append(torch.stack([semantic_key("choice", w) for w in menu]))
            ctx.append(features(prompt, bind=True))
        b = collate_items(items, 0)
        layout = {
            k: b[k]
            for k in (
                "marker_mask",
                "marker_pos",
                "option_ends",
                "option_order",
                "qtype",
                "attention_mask",
            )
        }
        if fixed is None:
            fixed = layout
        elif any(not torch.equal(layout[k], fixed[k]) for k in fixed):
            raise ValueError("nonuniform NCM menu layout")
        batches.append(
            dict(
                input_ids=b["input_ids"].short(),
                features=torch.stack(ctx).short(),
                keys=torch.stack(ks),
                label=b["label"],
            )
        )
    assert fixed is not None
    fixed["links"] = torch.arange(200)[:, None]
    data = {k: torch.cat([t[k] for t in batches]) for k in batches[0]}
    ids = data["input_ids"]
    if (
        ids.shape != (100000, 137)
        or len(set(map(bytes, ids[:, -65:].contiguous().numpy()))) != 100000
    ):
        raise ValueError("expected 100k distinct encoded context suffixes")
    print(ids.shape, flush=True)
    torch.save((data, fixed), ROOT / "choices.pt")


if __name__ == "__main__":
    fetch()
    build()
