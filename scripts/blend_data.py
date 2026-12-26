"""Additional public evaluation data. Only verified Parquet files under ignored runs."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("runs/blend")
FILES = {
    "restaurants": [
        "google-research-datasets/taskmaster2",
        "7ac2fb5bc8af83b559948d5afff1660f2e474302",
        "restaurant-search/train/0000.parquet",
        "d5bc0b783b5c303452030a39f02e01d21259263944e455023e6ae395d6bef888",
    ],
    "it-train": [
        "tasksource/it-support-tickets",
        "e0bbdcb96c84feaa394aaae9c48f8ba4b818451b",
        "data/train-00000-of-00001.parquet",
        "4d5ba276d4c4c7b2d0990a408630112df8467c57112173d39c6029b18efccc97",
    ],
    "it-test": [
        "tasksource/it-support-tickets",
        "e0bbdcb96c84feaa394aaae9c48f8ba4b818451b",
        "data/test-00000-of-00001.parquet",
        "988dbef79ea053389d17b32dcb5bccf510112e01356660f30969c0e728e176a8",
    ],
    "delivery": [
        "shaked08/food-delivery-support-tickets",
        "c90fb10aaee38ee21972c04b302d4708a0f11a90",
        "data/dataset.parquet",
        "91bfb7d949dfdc64780db41c73498e1f144a7b2cad7fa67b78c75c647f661775",
    ],
    "flights": [
        "google-research-datasets/taskmaster2",
        "7ac2fb5bc8af83b559948d5afff1660f2e474302",
        "flights/train/0000.parquet",
        "ff5d96b5818b3d6217dcea327ff812b72e0a4f430519bf3404b2e0bd1c72f205",
    ],
    "assistant": [
        "OpenAssistant/oasst1",
        "fdf72ae0827c1cda404aff25b6603abec9e3399b",
        "data/validation-00000-of-00001-134b8fd0c89408b6.parquet",
        "24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416",
    ],
    "extra": [
        "OpenAssistant/oasst1",
        "fdf72ae0827c1cda404aff25b6603abec9e3399b",
        "data/train-00000-of-00001-b42a775f407cee45.parquet",
        "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e",
    ],
}


def file(key, *, fetch=False):
    repo, rev, name, digest = FILES[key]
    dest = ROOT / (key + ".parquet")
    if fetch and not dest.exists():
        import requests

        r = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}", timeout=90)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != digest:
            raise ValueError(f"unverified download for {key}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".part")
        temp.write_bytes(r.content)
        temp.replace(dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected contents for {key}")
    return dest


def records(key, *cols):
    import pyarrow.parquet as pq

    return pq.read_table(file(key), columns=list(cols)).to_pylist()


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        for path in pool.map(lambda key: file(key, fetch=True), FILES):
            print(path.name, "verified")
