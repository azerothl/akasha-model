"""Create fixed, query-disjoint reranker pools from the original Cranfield files."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from benchmark_typed_rerank import bm25


def tagged_records(path):
    records = {}
    tag = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(".I "):
            identifier = str(int(line[3:]))
            if identifier in records:
                raise ValueError(f"duplicate record {identifier} in {path.name}")
            record = records[identifier] = defaultdict(list)
            tag = None
        elif line in {".T", ".A", ".B", ".W"}:
            tag = line
        elif tag is not None:
            record[tag].append(line.strip())
    return {key: " ".join(record[".T"] + record[".W"]).strip()
            for key, record in records.items()}


def prepare(directory, pool):
    docs = tagged_records(directory / "cran.all")
    queries = tagged_records(directory / "cran.qry")
    qrels = defaultdict(dict)
    with (directory / "cranqrel").open(encoding="utf-8") as handle:
        for line in handle:
            topic, doc, grade = (int(value) for value in line.split())
            if str(doc) not in docs or not 1 <= topic <= len(queries) or grade not in {-1, 1, 2, 3, 4}:
                raise ValueError("invalid Cranfield qrel")
            qrels[topic][str(doc)] = grade if grade > 0 else 0
    # The original qrels use the ordinal in cran.qry, independent of its .I value.
    if len(qrels) != len(queries) or len(docs) < pool:
        raise ValueError("missing Cranfield topics or insufficient documents")
    items = [{"id": key, "text": text} for key, text in docs.items()]
    order = sorted(qrels)
    random.Random(7).shuffle(order)
    test_topics = set(order[:len(order) // 3])
    train, test = [], []
    for topic, query in enumerate(queries.values(), 1):
        ranking = sorted(zip(items, bm25(query, items), strict=True),
                         key=lambda item: (-item[1], item[0]["id"]))[:pool]
        labels = qrels[topic]
        candidates = [{**item, "relevance": labels.get(item["id"], 0)} for item, _ in ranking]
        row = {"id": str(topic), "query": query, "candidates": candidates, "qrels": labels}
        (test if topic in test_topics else train).append(row)
    return train, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool", type=int, default=24)
    args = parser.parse_args()
    if not 2 <= args.pool <= 255 or args.input.resolve() == args.output.resolve():
        parser.error("use pool size 2-255 and distinct input and output directories")
    train, test = prepare(args.input, args.pool)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with (args.output / f"cranfield-{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
