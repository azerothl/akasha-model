"""Learn a separate routing policy for ambiguous Sudoku cells."""

import json
from collections import Counter
from time import perf_counter

import numpy as np
from choice_trials import evaluate, fit, sudoku_data
from continuous_fit import SEEDS

from akasha_model.routing import choose, fit_tree
from examples.sudoku.puzzle import DIGITS, PEERS, next_cell, puzzle, state
from examples.sudoku.refine import fit_refiner, ranker


def describe_board(board, i):
    visible = [board[j] for j in PEERS[i]]
    moves = sorted(DIGITS - set(visible))
    return [
        board.count("."),
        visible.count("."),
        len(moves),
        i // 9,
        i % 9,
        min(map(board.count, moves)),
        max(map(board.count, moves)),
    ]


def examples(boards):
    for board, solution in boards:
        while "." in board:
            moves, i = next_cell(board)
            if len(moves) > 1:
                yield board, i, sorted(moves), solution[i]
            board = board[:i] + solution[i] + board[i + 1 :]


def policy(rows, experts):
    costs = []
    features = []
    for board, i, moves, digit in rows:
        features.append(describe_board(board, i))
        loss = []
        for rank, price in zip(experts.values(), [0, 0.01, 0.015, 0.05], strict=True):
            scores = rank(board, i)
            best = max(moves, key=lambda d: scores[int(d) - 1])
            loss.append(float(best != digit) + price)
        costs.append(loss)
    return fit_tree(features, costs, depth=3, minimum=24)


def main():
    train = [puzzle(i) for i in range(32)]
    rows = list(examples([puzzle(i) for i in range(3000, 3128)]))
    test = [puzzle(i) for i in range(4000, 4064)]
    data = sudoku_data()
    print(json.dumps(dict(arm="ascending", **evaluate(test, None))), flush=True)
    for seed in SEEDS:
        experts = {}
        for name in ("v0", "bound"):
            score = fit(data.copy(), list("123456789"), name, "cuda", seed)
            experts[name] = lambda b, i, score=score: score(state(b, i))
        m = fit_refiner(train, seed, "cuda")
        for d in (1, 4):
            experts[f"rounds{d}"] = ranker(m, d, graph=True)
        tree = policy(rows, experts)
        calls = Counter()

        def route(board, i, tree=tree, experts=experts, calls=calls):
            name = list(experts)[choose(tree, describe_board(board, i))]
            calls[name] += 1
            return experts[name](board, i)

        for name, fn in {**experts, "routed": route}.items():
            times = []
            for _ in range(3):
                calls.clear()
                start = perf_counter()
                result = evaluate(test, fn)
                times.append(1000 * (perf_counter() - start))
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=name,
                        training=len(rows),
                        routes=calls,
                        ms=np.median(times),
                        **result,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
