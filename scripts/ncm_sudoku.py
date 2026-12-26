"""Use NCM puzzles strictly as external evaluation, never as demonstrations."""

import json
from collections import Counter

import torch
from choice_trials import choice_batches, fit, sudoku_data
from continuous_fit import SEEDS
from ncm_sample import ROOT, primitives
from shared_fit import optimize, story_batches

from akasha_model.hybrid import tiny
from akasha_model.hybrid_codes import pretrain
from akasha_model.shared import PreparedShared, Shared
from examples.sudoku.puzzle import puzzle, solve, state, validate
from examples.sudoku.refine import fit_refiner, ranker


def boards(level, n=128):
    folder = ROOT / "sudoku" / level
    clues = primitives(folder / "puzzles.pickle")
    answers = primitives(folder / "solutions.pickle")

    def parse(row):
        if len(row) != 89 or any(
            v != 10 if i % 10 == 9 else not 0 <= v <= 9 for i, v in enumerate(row)
        ):
            raise ValueError("invalid row")
        return "".join(str(v) if v else "." for v in row if v != 10)

    if len(answers) != 2000 or len(clues) != 2000:
        raise ValueError("invalid cohort size")
    for p, s in zip(clues[:n], answers[:n], strict=True):
        if p[0] != 11 or p[-1] != 11:
            raise ValueError("missing delimiters")
        b, a = parse(p[1:-1]), parse(s)
        validate(b)
        validate(a)
        if "." in a or any(x != "." and x != y for x, y in zip(b, a, strict=True)):
            raise ValueError("inconsistent solution")
        yield b, a


def main(scale=False, concept=False, distilled=False, grounded=False):
    distilled = distilled or grounded
    concept = concept or distilled
    scale = scale or concept
    train = [puzzle(i) for i in range(32)]
    test = {k: list(boards(k)) for k in ("easy", "medium", "hard")}
    assert not {x[1] for x in train}.intersection(a for cases in test.values() for _, a in cases)
    data = sudoku_data()
    if scale:
        from scale_fit import SIZES, model

        if concept:
            from concept_fit import model
    else:
        warm = story_batches("train", 2048)
    names = ("v0", *SIZES, "four") if scale else ("ascending", "v0", "shared", "ncm", "four")
    if distilled:
        from distill_audit import VerifiedFilter
        from distill_fit import fit as distill
        from fixed_filter import FixedFilter

        names = ("v0", 20000, "student", "four")
        if grounded:
            from ground_fit import tune, upgrade

            names = ("v0", 20000, "no_teacher", "grounded", "four")
    for seed in SEEDS:
        for name in names:
            if name == "ascending" and seed != SEEDS[0]:
                continue
            score = runner = rank4 = None
            if name == "v0":
                score = fit(data.copy(), list("123456789"), name, "cuda", seed)
            if name in ("shared", "ncm") or isinstance(name, int):
                torch.manual_seed(seed)
                q, batches = choice_batches(data.copy(), list("123456789"), "cuda", seed)
                m = model(seed, name) if scale else Shared(tiny()).cuda()
                m.residual.fit_prior((p for p, _ in data), bind=True)
                pretrain(m.generator.tokenizer, batches, 80)
                if name == "ncm":
                    optimize(m, warm, len(warm), seed, True)
                torch.manual_seed(seed + 1)
                optimize(m, batches, 160, seed, fields=1)
                if distilled:
                    runner = FixedFilter(m, [q], [], canonical_choice=False)
                    for b in batches:
                        b["weight"] = 1.0
                    student = distill(m, batches, seed, 120, transfer=0.0 if grounded else 0.25)
                else:
                    runner = PreparedShared(m, [q], canonical_choice=False, graph=True)
            if name == "grounded":
                torch.manual_seed(seed)
                updated = tune(upgrade(student), batches, seed, 100)
                runner = VerifiedFilter(updated, [q], [], canonical_choice=False)
            if name in ("student", "no_teacher"):
                runner = VerifiedFilter(student, [q], [], canonical_choice=False)
            if name == "four":
                rank4 = ranker(fit_refiner(train, seed, "cuda"), 4, graph=True)
            for level, cases in test.items():
                calls = Counter()

                def rank(b, i, name=name, calls=calls, score=score, runner=runner, rank4=rank4):
                    if name == "four":
                        return rank4(b, i)
                    if name == "v0":
                        return score(state(b, i))
                    p, arm, _ = runner.predict(state(b, i))
                    calls[arm] += 1
                    return p[0].tolist()

                hits = forced = valid = 0
                for b, a in cases:
                    result, stats = solve(b, None if name == "ascending" else rank, greedy=True)
                    hits += int(result == [a])
                    valid += bool(result)
                    forced += int(stats["branches"] == 0)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            arm=name,
                            level=level,
                            exact=hits,
                            valid=valid,
                            forced=forced,
                            calls=calls,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", action="store_true")
    parser.add_argument("--concept", action="store_true")
    parser.add_argument("--distilled", action="store_true")
    parser.add_argument("--grounded", action="store_true")
    args = parser.parse_args()
    main(args.scale, args.concept, args.distilled, args.grounded)
