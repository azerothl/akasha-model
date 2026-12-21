"""Paired soft-zone routing over exactly the legal host placements."""

import json
from statistics import mean
from time import perf_counter

import engine


def choose(options, routed):
    if not routed:
        return max(options, key=lambda o: o.heuristic_score)
    groups = {}
    for o in options:
        groups.setdefault(o.column // 3, []).append(o.heuristic_score)
    # Prefer zones with multiple good rotations without excluding other zones.
    prior = {k: mean(sorted(scores, reverse=True)[:3]) for k, scores in groups.items()}
    return max(options, key=lambda o: o.heuristic_score + 0.2 * prior[o.column // 3])


def play(seed, routed, limit=250):
    board = engine.empty_board()
    bag = engine.SevenBag(seed)
    lines = score = rejected = different = 0
    ms = []
    for _ in range(limit):
        piece = bag.next_piece()
        if engine.spawn_piece(board, piece) is None:
            break
        options = engine.enumerate_placements(board, piece)
        if not options:
            break
        start = perf_counter()
        selected = choose(options, routed)
        verified = engine.verify_placement(board, piece, selected.placement_id, options)
        ms.append((perf_counter() - start) * 1000)
        different += choose(options, True) != choose(options, False)
        if not verified.ok:
            rejected += 1
            break
        board, count = engine.lock_verified(board, piece, verified.placement)
        score += engine.score_for_clear(count, engine.level_for_lines(lines))
        lines += count
    return dict(
        seed=seed,
        routed=routed,
        lines=lines,
        score=score,
        locks=len(ms) - rejected,
        rejected=rejected,
        disagreements=different,
        ms=mean(ms),
    )


if __name__ == "__main__":
    for seed in range(10):
        for routed in (False, True):
            print(json.dumps(play(seed, routed)), flush=True)
