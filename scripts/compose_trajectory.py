"""Learn state and next expert decision from observed engine transitions."""

import json
import random

import torch
from torch import nn
from torch.nn import functional as F

from akasha_model.transition import Transition
from examples.tetris import engine as game


def profile(board):
    return [next((20 - i for i, row in enumerate(board) if row[j]), 0) for j in range(10)]


def histories(start, count):
    for seed in range(start, start + count):
        rng = random.Random(seed)
        board = game.empty_board()
        history = []
        for _ in range(32):
            piece = rng.choice(game.BAG_ORDER)
            moves = game.enumerate_placements(board, piece)
            if not moves:
                break
            move = max(moves, key=lambda m: m.heuristic_score)
            state = profile(board)
            board, _ = game.apply_lock(board, piece, move.occupied_cells)
            history.append(
                (
                    state,
                    game.BAG_ORDER.index(piece),
                    move.column,
                    move.rotation_index,
                    profile(board),
                )
            )
        yield history


def collect(start, count):
    rows = []
    for history in histories(start, count):
        for a, b, c in zip(history[3:], history[4:], history[5:], strict=False):
            rows.append((a[0], a[1:4], b[1:4], a[4], b[4], c[1], c[2]))
    return tuple(torch.tensor(x, device="cuda") for x in zip(*rows, strict=True))


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = Transition(31)
        del self.core.read
        self.height = nn.Linear(48, 10)
        self.policy = nn.Linear(17, 10)

    def advance(self, h, act):
        # Five latent updates conditioned on the same board and move.
        move = torch.cat([F.one_hot(a, n) for a, n in zip(act.T, (7, 10, 4), strict=True)], 1)
        x = torch.cat((h / 20, move), 1)
        _, latent = self.core.latent(x[:, None])
        return h + self.height(latent[:, -1])

    def forward(self, h, a, b, piece):
        one = self.advance(h, a)
        two = self.advance(one, b)
        return one, two, self.policy(torch.cat((two / 10, F.one_hot(piece, 7)), 1))


def run():
    train = collect(0, 128)
    test = collect(5000, 32)
    for seed in (17, 29, 41):
        torch.manual_seed(seed)
        m = Dynamics().cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=0.005, fused=True)
        for _ in range(800):
            idx = torch.randint(len(train[0]), (128,), device="cuda")
            h, a, b, y, z, p, c = [x[idx] for x in train]
            one, two, policy = m(h.float(), a, b, p)
            loss = (
                F.smooth_l1_loss(one, y.float())
                + F.smooth_l1_loss(two, z.float())
                + 0.25 * F.cross_entropy(policy, c)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            h, a, b, y, z, p, c = test
            results = {}
            for mode in ("real", "shuffled", "copy"):
                one, two, policy = m(
                    h.float(),
                    a.roll(1, 0) if mode == "shuffled" else a,
                    b.roll(1, 0) if mode == "shuffled" else b,
                    p,
                )
                if mode == "copy":
                    one = two = h.float()
                    policy = m.policy(torch.cat((two / 10, F.one_hot(p, 7)), 1))
                results[mode] = [
                    float((one - y).abs().mean()),
                    float((two - z).abs().mean()),
                    float((policy.argmax(1) == c).float().mean()),
                ]
            print(
                json.dumps(dict(seed=seed, train=len(train[0]), test=len(h), results=results)),
                flush=True,
            )


if __name__ == "__main__":
    run()
