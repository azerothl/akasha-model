"""Unique 9x9 puzzles. The ranker only orders legal alternatives."""

import random

DIGITS = set("123456789")
ROWS = [set(range(i, i + 9)) for i in range(0, 81, 9)]
COLS = [set(range(i, 81, 9)) for i in range(9)]
BOXES = [
    {r * 9 + c + i * 9 + j for i in range(3) for j in range(3)}
    for r in (0, 3, 6)
    for c in (0, 3, 6)
]
UNITS = ROWS + COLS + BOXES
PEERS = [set.union(*(u for u in UNITS if i in u)) - {i} for i in range(81)]


def validate(board):
    if len(board) != 81 or set(board) - DIGITS - {"."}:
        raise ValueError("expected 81 digits or dots")
    for unit in UNITS:
        clues = [board[i] for i in unit if board[i] != "."]
        if len(set(clues)) != len(clues):
            raise ValueError("duplicate clue")


def next_cell(board):
    return min(
        ((DIGITS - {board[j] for j in PEERS[i]}, i) for i, x in enumerate(board) if x == "."),
        key=lambda pair: len(pair[0]),
        default=(set(), None),
    )


def solve(board, rank=None, *, greedy=False, limit=1):
    validate(board)
    found = []
    stats = dict(nodes=0, branches=0, backtracks=0)

    def visit(b):
        stats["nodes"] += 1
        moves, i = next_cell(b)
        if i is None:
            found.append(b)
            return
        order = sorted(moves)
        if len(order) > 1:
            stats["branches"] += 1
            if rank:
                probs = rank(b, i)
                order.sort(key=lambda d: -probs[int(d) - 1])
        for d in order[:1] if greedy else order:
            n = len(found)
            visit(b[:i] + d + b[i + 1 :])
            if len(found) >= limit:
                return
            stats["backtracks"] += int(len(found) == n)

    visit(board)
    return found, stats


def puzzle(seed, holes=52):
    rng = random.Random(seed)

    def shuffle(seq):
        return rng.sample(list(seq), len(seq))

    def axes():
        return [3 * x + y for x in shuffle(range(3)) for y in shuffle(range(3))]

    digits = shuffle(sorted(DIGITS))
    rows, cols = axes(), axes()
    solution = "".join(digits[(3 * r + r // 3 + c) % 9] for r in rows for c in cols)
    board = solution
    for i in shuffle(range(81)):
        if board.count(".") >= holes:
            break
        trial = board[:i] + "." + board[i + 1 :]
        if len(solve(trial, limit=2)[0]) == 1:
            board = trial
    return board, solution


def state(board, i):
    return f"{i // 9} {i % 9} " + board
