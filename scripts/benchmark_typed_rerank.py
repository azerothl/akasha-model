"""Compare typed reranking with the input rank, BM25 and an optional local cross-encoder."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from benchmark_typed_gate import LocalScorer, sync

from akasha_model.checkpoints import load_any_checkpoint
from akasha_model.model import select_device
from akasha_model.offline import deny_network


def examples():
    topics = {
        "workspace archive": ("An archived workspace can be restored by its administrator.",
                              "Deleting the workspace permanently removes its archive."),
        "access token expiry": ("An access token expires after the configured session duration.",
                                "The workspace owner sets a retention duration for audit logs."),
        "backup encryption": ("Backups use envelope encryption with a per-tenant data key.",
                              "The console lists all backups by date and destination."),
        "failed invoice retry": ("An invoice retry runs automatically after a failed payment.",
                                 "You can export an invoice as soon as its export is ready."),
        "audit log retention": ("An administrator can set the audit log retention period.",
                                "Audit log events can be shown with a user's local time zone."),
        "session access revocation": ("Revoking a session immediately invalidates its access token.",
                                      "The session list shows devices seen in the last week."),
        "restore draft": ("Drafts can be restored from version history.",
                          "Drafts are private until an editor publishes them."),
        "download export": ("A completed export can be downloaded by its requester.",
                            "Exports remain encrypted while stored on the server."),
        "separate storage accounts": ("Two storage accounts can be attached to a workspace.",
                                      "Storage usage is listed by workspace, not by device."),
        "login notification": ("A notification is sent when a new device logs in.",
                               "Notifications can be muted during approved quiet hours."),
        "calendar permissions": ("Calendar permissions distinguish reading and editing.",
                                 "Calendar events can be exported to a local file."),
        "explicit approval for publishing": ("Publishing requires an editor's explicit approval.",
                                             "Publishing creates a new entry in the history."),
    }
    items = list(topics.items())
    result = []
    for index, (query, (positive, hard_negative)) in enumerate(items):
        distractors = [{"id": str(other), "text": pair[0], "relevance": 0}
                       for other, (_, pair) in enumerate(items) if other != index]
        candidates = [{"id": "hard-negative", "text": hard_negative, "relevance": 0}, *distractors]
        candidates.insert(index, {"id": str(index), "text": positive, "relevance": 1})
        result.append({"id": str(index), "query": query, "candidates": candidates})
    return result


def load_queries(path):
    if path is None:
        return examples()
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("queries need unique IDs")
    for row in rows:
        candidates = row["candidates"]
        if len(candidates) < 2 or len({item["id"] for item in candidates}) != len(candidates):
            raise ValueError("each query needs at least two unique candidate IDs")
        if any(not isinstance(item["id"], str) or not item["id"] for item in candidates):
            raise ValueError("candidate IDs must be nonempty strings")
        if any(type(item["relevance"]) is not int or not 0 <= item["relevance"] <= 10
               for item in candidates):
            raise ValueError("relevance must be an integer in [0, 10]")
        qrels = row.get("qrels")
        if qrels is not None and (not isinstance(qrels, dict) or
                any(type(grade) is not int or not 0 <= grade <= 10 for grade in qrels.values()) or
                any(qrels.get(item["id"], 0) != item["relevance"] for item in candidates)):
            raise ValueError("qrels must match candidate grades and be integers in [0, 10]")
    return rows


def ndcg(ranked, relevant, cutoff=10):
    def dcg(values):
        return sum((2 ** value - 1) / math.log2(index + 2)
                   for index, value in enumerate(values[:cutoff]))
    ideal = dcg(sorted(relevant.values(), reverse=True))
    return dcg([relevant.get(item, 0) for item in ranked]) / ideal if ideal else 0.0


def bm25(query, candidates):
    # BM25 over the supplied candidate pool. Tokenization is shared by query and documents.
    tokenize = r"\w+"
    docs = [Counter(re.findall(tokenize, item["text"].casefold())) for item in candidates]
    lengths = [sum(doc.values()) for doc in docs]
    average = sum(lengths) / len(docs) or 1.0
    frequencies = {term: sum(term in doc for doc in docs)
                   for term in sorted(set(re.findall(tokenize, query.casefold())))}
    idf = {term: math.log1p((len(docs) - df + 0.5) / (df + 0.5))
           for term, df in frequencies.items()}
    return [sum(weight * doc[term] * 2.2 / (doc[term] + 1.2 * (0.25 + 0.75 * length / average))
                for term, weight in idf.items()) for doc, length in zip(docs, lengths, strict=True)]


def typed_rank(scorer, query, candidates, kind):
    prompt = "Which passage provides the best evidence to answer the query?"
    if kind == "choice":
        options = [{"name": item["id"], "description": item["text"]} for item in candidates]
        row = {"context": {"query": query}, "questions": [
            {"id": "relevance", "type": "choice", "options": options,
             "instructions": prompt, "label": 0}]}
        return scorer.run([row])[0][0].probabilities["relevance"]
    rows = [{"context": item["text"], "questions": [
        {"id": "relevance", "type": "noul", "label": 0,
         "instructions": f"Query: {query}\nDoes the passage provide useful evidence?"}]}
        for item in candidates]
    return [result.probabilities["relevance"][1] for result in scorer.run(rows)[0]]


class CrossEncoder:
    def __init__(self, path, device, index, max_length=512):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device, self.index, self.max_length = device, index, max_length
        with deny_network():
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                path, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def __call__(self, query, candidates):
        batch = self.tokenizer([query] * len(candidates), [item["text"] for item in candidates],
                               padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt")
        logits = self.model(**batch.to(self.device)).logits
        if logits.shape[-1] == 1:
            return logits[:, 0].tolist()
        if not 0 <= self.index < logits.shape[-1]:
            raise ValueError("cross-encoder relevance label index is out of range")
        return logits.softmax(-1)[:, self.index].tolist()


def compare(rows, scorers, pools, device, repetitions):
    result = {}
    for pool in pools:
        for variant in ("original", "shuffled"):
            for name, run in scorers.items():
                timings, scores, positive_pools = [], [], 0
                for index, row in enumerate(rows):
                    candidates = row["candidates"][:pool]
                    if len(candidates) != pool:
                        continue
                    relevant = row.get("qrels")
                    if relevant is None:
                        relevant = {item["id"]: item["relevance"] for item in row["candidates"]}
                    if variant == "shuffled":
                        candidates = list(candidates)
                        random.Random(7 + index).shuffle(candidates)
                    positive_pools += any(item["relevance"] > 0 for item in candidates)
                    query = row["query"]
                    if not scores:
                        run(query, candidates)
                    for _ in range(repetitions):
                        sync(device)
                        start = perf_counter()
                        logits = run(query, candidates)
                        ordered = sorted(zip(candidates, logits, strict=True),
                                         key=lambda pair: (-pair[1], pair[0]["id"]))
                        sync(device)
                        timings.append((perf_counter() - start) * 1000)
                    scores.append(ndcg([item["id"] for item, _ in ordered], relevant))
                if scores:
                    result.setdefault(str(pool), {}).setdefault(variant, {})[name] = {
                        "queries": len(scores), "pools_with_relevant": int(positive_pools),
                        "ndcg_at_10": float(np.mean(scores)),
                        "latency_ms_p50_p95": np.percentile(timings, [50, 95]).tolist(),
                    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--cross-encoder", type=Path)
    parser.add_argument("--cross-encoder-max-length", type=int, default=512)
    parser.add_argument("--positive-index", type=int, default=1)
    parser.add_argument("--pools", type=int, nargs="+", default=(4, 8, 12))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not all(2 <= count <= 255 for count in args.pools) or min(args.threads, args.repetitions) < 1:
        parser.error("pools must contain 2–255 candidates, and threads and repetitions must be positive")
    if args.cross_encoder_max_length < 4:
        parser.error("the cross-encoder length must leave room for pair special tokens")
    if any(path is not None and path.resolve() == args.output.resolve()
           for path in (args.data, args.checkpoint)):
        parser.error("report must not overwrite the checkpoint or input data")
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    with deny_network():
        loaded = load_any_checkpoint(args.checkpoint, device)
    scorer = LocalScorer(loaded, device)
    scorers = {"input_rank": lambda _query, candidates: list(range(len(candidates), 0, -1)),
               "bm25": bm25,
               "noul": lambda query, candidates: typed_rank(scorer, query, candidates, "noul"),
               "choice": lambda query, candidates: typed_rank(scorer, query, candidates, "choice")}
    if args.cross_encoder:
        scorers["cross_encoder"] = CrossEncoder(args.cross_encoder, device, args.positive_index,
                                                args.cross_encoder_max_length)
    report = {"dataset": args.data.name if args.data else "synthetic support retrieval v1",
              "checkpoint": args.checkpoint.name, "device": str(device), "threads": args.threads,
              "results": compare(load_queries(args.data), scorers, args.pools, device, args.repetitions),
              "cross_encoder": args.cross_encoder.name if args.cross_encoder else "unavailable",
              "cross_encoder_max_length": args.cross_encoder_max_length if args.cross_encoder else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
