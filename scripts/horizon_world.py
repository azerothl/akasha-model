"""Compare action-conditioned forecasts on identical engine trajectories."""

import argparse
import json

import torch
from compose_trajectory import Dynamics, histories
from torch.nn import functional as F

from akasha_model.horizon import Direct
from akasha_model.refine import HybridWorld


def windows(start, count):
    rows = []
    for history in histories(start, count):
        for i in range(3, len(history) - 8):
            seq = history[i : i + 9]
            rows.append(
                (
                    seq[0][0],
                    [r[1:4] for r in seq[:8]],
                    [seq[j - 1][4] for j in (1, 2, 4, 8)],
                    [seq[j][1] for j in (1, 2, 4, 8)],
                    [seq[j][2] for j in (1, 2, 4, 8)],
                )
            )
    return tuple(torch.tensor(x, device="cuda") for x in zip(*rows, strict=True))


def rollout(model, h, actions, pieces):
    states = []
    for i, action in enumerate(actions.unbind(1), 1):
        h = model.advance(h, action)
        if i in (1, 2, 4, 8):
            states.append(h)
    pred = torch.stack(states, 1)
    return pred, model.policy(torch.cat((pred / 10, F.one_hot(pieces, 7)), 2)), None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    train = windows(0, 128)
    test = windows(5000, 32)
    for seed in (17, 29, 41):
        torch.manual_seed(seed)
        batches = torch.randint(len(train[0]), (800, 128), device="cuda")
        for arm in (
            ("continuous", "hybrid", "residual")
            if args.hybrid
            else ("previous", "continuous", "vq")
        ):
            torch.manual_seed(seed)
            if arm in ("hybrid", "residual"):
                m = HybridWorld(arm == "residual").cuda()
            else:
                m = (Dynamics() if arm == "previous" else Direct(arm == "vq")).cuda()
            opt = torch.optim.AdamW(m.parameters(), lr=0.005, fused=True)
            for idx in batches:
                h, a, y, p, c = [x[idx] for x in train]
                if arm == "previous":
                    one, two, policy = m(h.float(), a[:, 0], a[:, 1], p[:, 1])
                    loss = (
                        F.smooth_l1_loss(one, y[:, 0].float())
                        + F.smooth_l1_loss(two, y[:, 1].float())
                        + 0.25 * F.cross_entropy(policy, c[:, 1])
                    )
                else:
                    pred, policy, cost, _ = m(h.float(), a, p)
                    loss = (
                        2 * F.smooth_l1_loss(pred, y.float())
                        + 0.25 * F.cross_entropy(policy.flatten(0, 1), c.flatten())
                        + cost
                    )
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                h, a, y, p, c = test
                for shift in (0, 97):
                    fn = rollout if arm == "previous" else Direct.forward
                    pred, policy, _, codes = fn(m, h.float(), a.roll(shift, 0), p)
                    print(
                        json.dumps(
                            dict(
                                seed=seed,
                                arm=arm,
                                shift=shift,
                                codes=[len(t.unique()) for t in codes]
                                if arm == "residual"
                                else len(codes.unique())
                                if codes is not None
                                else None,
                                train=len(train[0]),
                                test=len(h),
                                mae=(pred - y).abs().mean((0, 2)).tolist(),
                                accuracy=(policy.argmax(2) == c).float().mean(0).tolist(),
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
