"""Independent Tiny choice tasks. Enable the word generation probe with --text."""

import argparse
import json
import random

import numpy as np
import torch

from akasha_model.continuous import PreparedSchema
from akasha_model.decision import collate_items
from akasha_model.hybrid import Hybrid, tiny
from akasha_model.hybrid_bench import COLLATOR, train
from akasha_model.hybrid_codes import pretrain, semantic_key
from akasha_model.hybrid_loss import Weights
from akasha_model.robust import features
from examples.sudoku.puzzle import next_cell, puzzle, solve, state


def choice_batches(data, options, device, seed):
    torch.manual_seed(seed)
    q = dict(id="move", type="choice", instructions="next", options=options)
    keys = torch.stack([semantic_key("choice", d) for d in options])
    rng = random.Random(seed)
    rng.shuffle(data)
    batches = []
    for start in range(0, len(data), 32):
        chunk = data[start : start + 32]
        rows = []
        for prompt, word in chunk:
            indices = list(range(len(options)))
            for order in (indices, rng.sample(indices, len(indices))):
                rows.append(
                    COLLATOR.encode_question(prompt, dict(q, label=options.index(word)), order)
                )
        b = collate_items(rows, 0)
        b.update(
            group_size=torch.tensor([2]),
            links=torch.arange(len(rows))[:, None],
            keys=keys[b["option_order"]],
            features=torch.stack([features(p) for p, _ in chunk]).repeat_interleave(2, 0),
        )
        batches.append({k: v.to(device) for k, v in b.items()})
    return q, batches


def fit(data, options, variant, device, seed):
    q, batches = choice_batches(data, options, device, seed)
    m = tiny()
    if variant != "v0":
        m = Hybrid(m, variant)
    if variant == "bound":
        m.residual.fit_prior((p for p, _ in data), bind=True)
    m.to(device)
    if variant != "v0":
        pretrain(m.generator.tokenizer, batches, 80)
    train(m, batches, seed, 160, Weights(coherence=0))
    reader = PreparedSchema(m.eval(), [q], canonical_choice=False, graph=device == "cuda")
    return lambda prompt: reader.probabilities(prompt)[0].tolist()


def sudoku_data():
    rows = []
    for j in range(32):
        b, answer = puzzle(j)
        while "." in b:
            _, i = next_cell(b)
            rows.append((state(b, i), answer[i]))
            b = b[:i] + answer[i] + b[i + 1 :]
    return rows


def evaluate(puzzles, rank):
    total = dict(greedy=0, solved=0, nodes=0, branches=0, backtracks=0)
    for board, answer in puzzles:
        results, stats = solve(board, rank)
        total["greedy"] += int(solve(board, rank, greedy=True)[0] == [answer])
        total["solved"] += int(results == [answer])
        for key in stats:
            total[key] += stats[key]
    return total


def sentences():
    for i, animal in enumerate(["chat", "chien", "lion", "loup"]):
        for j, color in enumerate(["noir", "gris", "blanc", "roux"]):
            for k, verb in enumerate(["court", "dort", "saute", "joue"]):
                yield (
                    (i + j + k) % 4 == 0,
                    f"{verb} {color} {animal} :",
                    ["le", animal, color, verb, ".", "<end>"],
                )


def steps(prompt, words):
    for w in words:
        yield prompt, w
        prompt += " " + w


def generate(score, vocab, prompt, limit=10):
    words = []
    for _ in range(limit):
        w = vocab[int(np.argmax(score(prompt)))]
        if w == "<end>":
            return words, True
        words.append(w)
        prompt += " " + w
    return words, False


def text_probe(name, device, seed):
    rows = [pair for held, p, w in sentences() if not held for pair in steps(p, w)]
    vocab = sorted({w for _, w in rows})
    score = fit(rows, vocab, name, device, seed)
    hits = []
    samples = []
    for held, p, w in sentences():
        if held:
            hits.extend(vocab[int(np.argmax(score(x)))] == y for x, y in steps(p, w))
            generated, ended = generate(score, vocab, p)
            samples.append((p, " ".join(generated), ended, ended and generated == w[:-1]))
    return dict(
        token=np.mean(hits),
        exact=sum(s[3] for s in samples),
        ended=sum(s[2] for s in samples),
        sample=samples[0],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--text", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    puzzles = [puzzle(i) for i in range(1000, 1032)]
    print(json.dumps(dict(arm="ascending", sudoku=evaluate(puzzles, None))), flush=True)
    data = sudoku_data()
    for name in ("v0", "continuous", "robust"):
        score = fit(data.copy(), list("123456789"), name, args.device, args.seed)
        result = dict(
            arm=name, sudoku=evaluate(puzzles, lambda b, i, score=score: score(state(b, i)))
        )
        if args.text:
            result["text"] = text_probe(name, args.device, args.seed)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
