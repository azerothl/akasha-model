"""Fetch pinned public data into ignored run storage. No credentials or remote code."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from akasha_model.ledger import SUPPORT

ROOT = Path("runs/bridge")
FILES = {
    **{
        domain: (
            "google-research-datasets/taskmaster2",
            "7ac2fb5bc8af83b559948d5afff1660f2e474302",
            [f"{domain}/train/0000.parquet"],
        )
        for domain in ("hotels", "food-ordering")
    },
    "paired": (
        "telepatia-ai/typed-decisions-pt-es",
        "8c85a4d2017c12599857ad083f87536fa6424596",
        [f"data/{part}.{lang}.jsonl" for lang in ("pt", "es") for part in ("train", "test")],
    ),
    "sid": (
        "luigicfilho/sid",
        "43fad0f7d60bd1dfb0402c8632deb2cbc13f4731",
        ["train.csv", "val.csv", "test.csv", "intents.json"],
    ),
    "chat": (
        "RichardSakaguchiMS/brazilian-customer-service-conversations",
        "5e95288bd3152d9bb86056dcc53e1b492727563e",
        [f"data/{part}.jsonl" for part in ("train", "validation", "test")],
    ),
    "human": (
        "m-lagnajit/calibrated-typed-decisions",
        "06b9121e4adb0ea425ca773514f0112632d0a59d",
        [f"data/{part}-00000-of-00001.parquet" for part in ("train", "validation", "test")],
    ),
}


SHA256 = {
    "chat/test.jsonl": "b3dc62434b68e125336f1403c3cbb40d20dfa37acef8450dd4ebbab159bd3755",
    "chat/train.jsonl": "006ccd0d61d38544799792fbdf89752b755ac7e0b327bbd65381286c86c0d53d",
    "chat/validation.jsonl": "727c74adbd030071b90b9570492eef12aae635f514760d723b33d64ceabb2222",
    "food-ordering/0000.parquet": "ef864701ca2226026edfda2d3fbe400774feb75e5456bf82086df92d4782b129",
    "hotels/0000.parquet": "f533eaf855546fe4aac30402428afdf7054beff0dc9331a33a2269380a5abdb4",
    "human/test-00000-of-00001.parquet": "8ee623198e4b2716f27366947e64292cb0fabf4740d8dbd0cc5081ba7a1402d9",
    "human/train-00000-of-00001.parquet": "ea41f17d78ab55b78002dd3c4b3f0ed919b6ba645ba61cdb549c85a10851eceb",
    "human/validation-00000-of-00001.parquet": "9a6254649a79d8eef8701b27825567981a559bd352c192128df42840bf2a4b10",
    "paired/test.es.jsonl": "10d7cf527584705a21fe1b4d4d0785a0618e70bd01203d32c58c59a7c8076d7c",
    "paired/test.pt.jsonl": "64d8f9ef9354c7d21746f29beeaa99b03ce9459608cd90e41b1b2260e623d8e5",
    "paired/train.es.jsonl": "f704cfc1077ba6225487273cac67e78a9ce78411fbc98cfdb43b85e58d7174a9",
    "paired/train.pt.jsonl": "6580cf7819c82d4b1a7df39920a168ff305ff3077ae63e93ef7e9d650125e2a0",
    "sid/intents.json": "02191bd7e9fea185f25b71d5f78b071f7cb7896430fcacaf966f09426b3fe420",
    "sid/test.csv": "ca5b100fd9828b1aed7de032d997b1203bc7e07e8f6594dab3498763b4a4a157",
    "sid/train.csv": "e78b6c331e4c254d5504b9de671284f88cb7e1d0dce8a4502c7686e9d59cc1eb",
    "sid/val.csv": "12790954dc9fe9153181fd476c8811301a97761d30117987f6cef6a79b290ce7",
}


def translated(r, t, lang):
    if r["id"] != t["id"] or t["workflow"] != r["workflow"] or lang != t["language"]:
        raise ValueError("unmatched translation")
    ties = 0
    for q in r["questions"]:
        gold = t["gold"][q["id"]]
        names = [z["name"] for z in q.get("options", ())] or (
            [str(i) for i in range(len(q["levels"]))] if "levels" in q else ["false", "true"]
        )
        probs = [gold["probabilities"][k] for k in names]
        if not np.allclose(probs, q["target"], rtol=0, atol=1e-5):
            raise ValueError("changed distribution")
        if names[q["label"]] != gold["label"]:
            if probs[q["label"]] != max(probs) or gold["probabilities"][gold["label"]] != max(
                probs
            ):
                raise ValueError("changed label")
            ties += 1
    c = dict(t["state"])
    if r["workflow"] == SUPPORT:
        mapping = {"cliente": "customer", "agente": "agent"}
        c["thread"] = [dict(m, role=mapping[m["role"]]) for m in c["thread"]]
        assert [m["role"] for m in c["thread"]] == [m["role"] for m in r["context"]["thread"]]
    return dict(r, context=c, locale=lang), ties


def verify(key, name, data):
    if hashlib.sha256(data).hexdigest() != SHA256[f"{key}/{name}"]:
        raise ValueError(f"Dataset content mismatch for {key}/{name}")


def fetch(job):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    key, repo, rev, path = job
    dest = ROOT / key / Path(path).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
                )
            ),
        )
        if not dest.exists():
            r = session.get(
                f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}", timeout=60
            )
            r.raise_for_status()
            if r.content.startswith((b"<!DOCTYPE", b"version https://git-lfs")):
                raise ValueError(f"unexpected download for {path}")
            verify(key, dest.name, r.content)
            temp = dest.with_suffix(".part")
            temp.write_bytes(r.content)
            temp.replace(dest)
    verify(key, dest.name, dest.read_bytes())
    print(key, dest.name, "verified", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, [(k, r, v, f) for k, (r, v, fs) in FILES.items() for f in fs]))
