"""Compare fixed search and learned branch orders on identical Sudoku boards."""

import argparse
import json
from time import perf_counter

from choice_trials import evaluate, fit, sudoku_data
from continuous_fit import SEEDS

from examples.sudoku.puzzle import puzzle, state
from examples.sudoku.refine import fit_refiner, ranker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    device = parser.parse_args().device
    train = [puzzle(i) for i in range(32)]
    test = [puzzle(i) for i in range(1000, 1032)]
    fresh = [puzzle(i) for i in range(2000, 2032)]
    data = sudoku_data()

    def bench(seed, arm, rank):
        for cohort, boards in [("prior", test), ("fresh", fresh)]:
            start = perf_counter()
            result = evaluate(boards, rank)
            print(
                json.dumps(
                    dict(
                        seed=seed, arm=arm, cohort=cohort, seconds=perf_counter() - start, **result
                    )
                ),
                flush=True,
            )

    bench(0, "ascending", None)
    for seed in SEEDS:
        for name in ("v0", "robust"):
            score = fit(data.copy(), list("123456789"), name, device, seed)
            bench(seed, name, lambda b, i, score=score: score(state(b, i)))
        m = fit_refiner(train, seed, device)
        for rounds in (1, 4):
            bench(seed, f"rounds{rounds}", ranker(m, rounds))
            if device == "cuda":
                bench(seed, f"graph{rounds}", ranker(m, rounds, graph=True))


if __name__ == "__main__":
    main()
