"""Reproduce the local cache, evidence, uncertainty and documentation ranking evaluations."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from benchmark_typed_rerank import bm25, ndcg, typed_rank

from akasha_model import (
    ChoiceQuestion,
    DecisionRequest,
    NoulQuestion,
    OptionSpec,
    ScoreLevel,
    ScoreQuestion,
)
from akasha_model.evidence import EvidenceRule, locate_evidence
from akasha_model.inference import DecisionScorer, decision_request_from_dict
from akasha_model.offline import measure_rss_mb
from akasha_model.rerank import LocalReranker, Passage

SUPPORT = (
    ("using-the-tool-gate.md", "Invocation budgets", "Where does the host decrement the invocation budget?",
     "Que renvoie le gate si le budget d’appels est épuisé ?"),
    ("using-the-tool-gate.md", "Catalog constraints", "Configure an allowlist for catalog tools",
     "Ajouter une liste de capacités et d’outils autorisés dans le catalogue"),
    ("using-the-tool-gate.md", "Authority profiles", "How do I require clarification or escalate a high-risk request?",
     "Comment demander une clarification ou faire remonter une décision à risque ?"),
    ("using-the-tool-gate.md", "MASK layout", "When are state tokens truncated by the schema-first layout?",
     "Comment choisir entre état d’abord et schéma d’abord pour MASK ?"),
    ("using-the-tool-gate.md", "Wire JSON contract", "Where is the versioned schema for Rust bridges?",
     "Quel contrat JSON les ponts Rust doivent-ils utiliser ?"),
    ("using-the-tool-gate.md", "Audit envelopes", "How to attach a request ID and verify audit integrity?",
     "Comment vérifier l’intégrité d’une enveloppe d’audit ?"),
    ("games-cuda-stockfish.md", "Device flags", "Which device flag forces CUDA for the game example?",
     "Comment lancer le jeu sur CUDA ou CPU ?"),
    ("games-cuda-stockfish.md", "Stockfish", "Install Stockfish and make it discoverable on PATH",
     "Où placer l’exécutable Stockfish pour le test d’échecs ?"),
    ("path-b-offline.md", "Message d’absence", "How should the application report missing model weights?",
     "Quel message afficher si les poids du modèle sont absents ?"),
    ("path-b-offline.md", "Chargement sans réseau", "How to load a local offline checkpoint?",
     "Comment charger les poids sans accès au Hub ?"),
    ("mix-dataset.md", "Provenance fields", "Which provenance fields are required for mix dataset rows?",
     "Quels champs déclarent la provenance et la licence d’une ligne ?"),
    ("typed-decision-pilots.md", "Evidence references", "Are text evidence offsets Unicode?",
     "Comment échapper un pointeur JSON dans une preuve ?"),
)


def latency(values):
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50_ms": float(p50), "p95_ms": float(p95)}


def cache_evaluation(scorer):
    state = {"request": "Classify the support ticket and check its required fields.",
             "notes": "The workspace notes are available in the archive. " * 12}
    started = perf_counter()
    prepared = scorer.prepare_state(state)
    cold_ms = (perf_counter() - started) * 1000
    result = {}
    for count in (1, 4, 16):
        questions = []
        for index in range(count):
            identifier = f"q{index}"
            if index % 3 == 0:
                questions.append(ChoiceQuestion(identifier, "Choose the destination.",
                                                (OptionSpec("archive"), OptionSpec("help"))))
            elif index % 3 == 1:
                questions.append(NoulQuestion(identifier, "Is a note present?"))
            else:
                questions.append(ScoreQuestion(identifier, "Rate completeness.",
                                               (ScoreLevel("low"), ScoreLevel("high"))))
        request = DecisionRequest(state, tuple(questions))
        paired = (scorer.predict(request), scorer.predict(request, prepared=prepared))
        samples = defaultdict(list)
        for index in range(120):
            order = (("direct", None), ("reused", prepared))
            for name, handle in order[::(-1 if index % 2 else 1)]:
                started = perf_counter()
                scorer.predict(request, prepared=handle)
                samples[name].append((perf_counter() - started) * 1000)
        before, after = paired
        drift = max(abs(value - after[key]["probabilities"][label])
                    for key, answer in before.items() for label, value in answer["probabilities"].items())
        result[str(count)] = {name: latency(values) for name, values in samples.items()} | {
            "max_probability_delta": drift,
        }
    return {"requests": result, "prepare_ms": cold_ms, "cached_tensor_bytes": scorer.cached_tensor_bytes}


def evidence_evaluation():
    cases = (
        ("Approval is granted. Approval is granted.", "Approval is granted.", 2),
        ("Approval is not granted.", "Approval is granted.", 0),
        ("The quote does not say 'Approval is granted'.", "Approval is granted.", 0),
        ("♫ En-tête. L’accord est donné !", "L’accord est donné.", 1),
        ("L’accord n’est pas donné.", "L’accord est donné.", 0),
        ("La pièce est prête. L’envoi est autorisé.", "L’envoi est autorisé.", 1),
    )
    samples, matches, expected, correct = [], 0, 0, 0
    for state, sentence, count in cases:
        for _ in range(100):
            started = perf_counter()
            refs = locate_evidence(state, (EvidenceRule("q", "true", sentences=(sentence,)),))
            samples.append((perf_counter() - started) * 1000)
        matches += len(refs)
        expected += count
        correct += sum(state[r["start"]:r["end"]] == r["quote"]
                       and r["quote"].rstrip(".!").strip() == sentence.rstrip(".!") for r in refs)
    return {"cases": len(cases), "exact_matches": correct, "returned": matches, "expected": expected,
            "precision": correct / matches, "recall": correct / expected, **latency(samples)}


def uncertainty_evaluation(scorer, directory):
    samples = {}
    all_families = set()
    for split in ("train", "validation", "test", "ood"):
        with (directory / f"{split}.jsonl").open(encoding="utf-8") as data, (
            directory / f"{split}.metadata.jsonl"
        ).open(encoding="utf-8") as metadata:
            groups = {}
            for row, meta in zip(data, metadata, strict=True):
                group = json.loads(meta)["family"]
                groups.setdefault(group, row)
        if all_families.intersection(groups):
            raise ValueError("dataset splits must have disjoint families")
        all_families.update(groups)
        if split in ("test", "ood"):
            samples[split] = list(groups.values())
    report = {}
    for split, rows in samples.items():
        pairs = []
        for raw in rows:
            row = json.loads(raw)
            route = next(q for q in row["questions"] if q["id"] == "route")
            options = [option["name"] for option in route["options"]]
            if "other" not in options or "insufficient_context" not in options:
                continue
            payload = {"context": row["context"], "questions": [{**route,
                "no_candidate": "other", "insufficient_context": "insufficient_context"}]}
            pairs.append((decision_request_from_dict(payload), options[route["label"]]))
        report[split] = {"families": len(pairs), **uncertainty_metrics(scorer, pairs)}
    controls = []
    for action, alternative, unrelated, request, ambiguous in (
        ("billing", "shipping", "display", "Update the shipping address", "Update my address"),
        ("schedule", "cancel", "archive", "Schedule an appointment", "Change an appointment"),
        ("download", "delete", "tag", "Delete that draft", "Do something with the draft"),
        ("signer", "imprimer", "planifier", "Signer le document", "Traiter le document"),
        ("réparer", "rembourser", "archiver", "Rembourser la commande", "Régler le problème de commande"),
        ("exporter", "importer", "choisir", "Exporter la fiche", "Transférer la fiche"),
    ):
        # Use the action named by each explicit request as its held-out label.
        gold = next(name for name in (action, alternative) if name.casefold() in request.casefold())
        remaining = alternative if gold == action else action
        for state, menu, label in (
            (request, (action, alternative), gold),
            (request, (remaining, unrelated), "other"),
            ([], (action, alternative), "insufficient_context"),
            (ambiguous, (action, alternative), "insufficient_context"),
        ):
            question = ChoiceQuestion(
                "route", "Choose the best matching action. Use other when none fits. "
                         "Use insufficient_context when the request lacks a clear goal.",
                tuple(map(OptionSpec, (*menu, "other", "insufficient_context"))),
                no_candidate="other", insufficient_context="insufficient_context",
            )
            controls.append((DecisionRequest(state, (question,)), label))
    report["authored_controls"] = {"families": 6, "rows": len(controls),
                                   **uncertainty_metrics(scorer, controls)}
    return report


def uncertainty_metrics(scorer, pairs):
    counts = defaultdict(Counter)
    predictions, losses, briers = [], [], []
    for index in range(0, len(pairs), 24):
        batch = pairs[index:index + 24]
        scored = scorer.predict_many([request for request, _ in batch])
        for (_, gold), answers in zip(batch, scored, strict=True):
            result = answers["route"]
            probabilities = result["probabilities"]
            expected = {"other": "no_candidate", "insufficient_context": gold}.get(gold, "selected")
            counts[expected][result["status"]] += 1
            losses.append(-math.log(max(probabilities[gold], 1e-12)))
            briers.append(sum((p - (label == gold)) ** 2 for label, p in probabilities.items()))
            predictions.append(result["status"] == "selected")
    return {"nll": mean(losses), "brier": mean(briers),
            "coverage": mean(predictions), "status_counts": counts}


def support_corpus():
    root = Path(__file__).resolve().parents[1] / "docs"
    passages = []
    for name in sorted({item[0] for item in SUPPORT}):
        body = (root / name).read_text(encoding="utf-8")
        for section in re.split(r"(?m)(?=^#{2,3} )", body)[1:]:
            title = section.splitlines()[0].lstrip("# ")
            passages.append({"id": f"{name}:{title}", "text": section[:1400]})
    for name, title, *queries in SUPPORT:
        gold, = [item["id"] for item in passages if item["id"].startswith(f"{name}:{title}")]
        for query in queries:
            ranked = sorted(zip(passages, bm25(query, passages), strict=True),
                            key=lambda pair: (-pair[1], pair[0]["id"]))
            yield query, [item for item, _ in ranked[:12]], gold


def rerank_evaluation(scorer, reranker):
    report = {}
    samples = list(support_corpus())
    baselines = {
        "input": lambda _query, candidates: [item["id"] for item in candidates],
        "pool_bm25": lambda query, candidates: rank_scores(candidates, bm25(query, candidates)),
        "noul": lambda query, candidates: rank_scores(candidates, typed_rank(scorer, query, candidates, "noul")),
        "choice": lambda query, candidates: rank_scores(candidates, typed_rank(scorer, query, candidates, "choice")),
        "cross_encoder": lambda query, candidates: [
            item.id for item in reranker.rank(query, [Passage(**item) for item in candidates])
        ],
    }
    for size in (4, 8, 12):
        report[str(size)] = {}
        for shuffled in (False, True):
            scores = defaultdict(list)
            for index, (query, pool, gold) in enumerate(samples):
                candidates = pool[:size]
                if shuffled:
                    random.Random(index + 7).shuffle(candidates)
                for name, run in baselines.items():
                    if not index:
                        run(query, candidates)
                    started = perf_counter()
                    ranked = run(query, candidates)
                    scores[name].append((ndcg(ranked, {gold: 1}), gold in ranked[:10],
                                         (perf_counter() - started) * 1000))
            report[str(size)]["shuffled" if shuffled else "original"] = {
                name: {"ndcg_at_10": mean(row[0] for row in rows),
                       "recall_at_10": mean(row[1] for row in rows), **latency([row[2] for row in rows])}
                for name, rows in scores.items()
            }
    return report


def rank_scores(items, scores):
    return [item["id"] for item, _ in sorted(zip(items, scores, strict=True), key=lambda pair: -pair[1])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--official-data", type=Path)
    parser.add_argument("--cross-encoder", type=Path)
    parser.add_argument("--rerank-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.cross_encoder) != bool(args.rerank_checkpoint):
        parser.error("supply both cross-encoder and typed rerank checkpoints")
    torch.set_num_threads(2)
    scorer = DecisionScorer(args.checkpoint, device=args.device, cache_bytes=262144)
    report = {"device": args.device, "cache": cache_evaluation(scorer),
              "evidence": evidence_evaluation(), "cache_peak_process_rss_mib": measure_rss_mb()}
    if args.official_data:
        report["uncertainty"] = uncertainty_evaluation(scorer, args.official_data)
    if args.cross_encoder:
        reranker = LocalReranker(args.cross_encoder, device=args.device, max_length=256)
        typed = DecisionScorer(args.rerank_checkpoint, device=args.device)
        report["support_rerank"] = rerank_evaluation(typed._scorer, reranker)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
