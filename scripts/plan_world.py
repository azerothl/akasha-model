"""Counterfactual two-lock planning on legal actions, scored by the engine."""

import json
import random
from pathlib import Path

import torch
from compose_trajectory import profile
from horizon_world import windows
from torch.nn import functional as F

from akasha_model.refine import HybridWorld
from examples.tetris import engine as game

OUT = Path("runs/planning")


def candidates():
    samples = []
    for seed in range(7000, 7032):
        rng = random.Random(seed)
        choices = random.Random(seed + 1000)
        board = game.empty_board()
        pieces = rng.choices(game.BAG_ORDER, k=22)
        for i, piece in enumerate(pieces[:-1]):
            moves = game.enumerate_placements(board, piece)
            if i >= 6 and i % 2 == 0:
                branches = []
                for first in choices.sample(moves, 4):
                    after, _ = game.apply_lock(board, piece, first.occupied_cells)
                    second = pieces[i + 1]
                    legal = game.enumerate_placements(after, second)

                    def action(move):
                        return [game.BAG_ORDER.index(move.piece), move.column, move.rotation_index]

                    for other in choices.sample(legal, 4):
                        final, _ = game.apply_lock(after, second, other.occupied_cells)
                        branches.append(
                            ([action(first), action(other)], profile(after), profile(final))
                        )
                samples.append((profile(board), *zip(*branches, strict=True)))
            best = max(moves, key=lambda m: m.heuristic_score)
            board, _ = game.apply_lock(board, piece, best.occupied_cells)
    return [torch.tensor(t, device="cuda") for t in zip(*samples, strict=True)]


def cost(h):
    return h.float().mean(-1) + 0.5 * h.diff(dim=-1).abs().float().mean(-1)


@torch.no_grad()
def compare(model, data):
    h, a, y, z = data
    acts = F.pad(a.flatten(0, 1), (0, 0, 0, 6))
    pred = model(
        h.float().repeat_interleave(16, 0),
        acts,
        torch.zeros(len(acts), 4, device="cuda", dtype=torch.long),
    )[0]
    one, two = cost(pred[:, :2]).reshape(len(h), 16, 2).unbind(-1)
    actual = cost(y) + cost(z)
    # First move myopically, then select its best predicted continuation.
    greedy = one[:, ::4].argmin(1)
    idx = torch.arange(len(h), device=h.device)
    greedy = 4 * greedy + two.reshape(-1, 4, 4)[idx, greedy].argmin(1)
    best = actual.amin(1)
    result = {"random": float(actual.mean()), "oracle": float(best.mean()), "n": len(h)}
    for name, pick in (("greedy", greedy), ("plan", (one + two).argmin(1))):
        score = actual[idx, pick]
        result[name] = [
            float(score.mean()),
            float((score - best).mean()),
            int((score == best).sum()),
        ]
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    data = windows(0, 128)
    test = candidates()
    for seed in (17, 29, 41):
        torch.manual_seed(seed)
        batches = torch.randint(len(data[0]), (800, 128), device="cuda")
        torch.manual_seed(seed)
        m = HybridWorld().cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=0.005, fused=True)
        for idx in batches:
            h, a, y, p, c = [x[idx] for x in data]
            pred, policy, _, _ = m(h.float(), a, p)
            loss = 2 * F.smooth_l1_loss(pred, y.float()) + 0.25 * F.cross_entropy(
                policy.flatten(0, 1), c.flatten()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.save(m.state_dict(), OUT / f"world-{seed}.pt")
        print(json.dumps(dict(seed=seed, **compare(m.eval(), test))), flush=True)


if __name__ == "__main__":
    main()
