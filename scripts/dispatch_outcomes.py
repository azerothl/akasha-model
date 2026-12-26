"""One prefix and five future observations per case. No typed risk claims."""

import json
from itertools import pairwise

DAY = 86400
WINDOW = 14 * DAY


def example(events, cuts, *, at=None):
    """Split before inspecting the future. Include all ties in the observed prefix."""
    if not events or (at is None and len(events) < 3) or (at is not None and at < events[0][0]):
        return None
    now = events[2][0] if at is None else at
    split = next(
        (
            i
            for i, (start, end) in enumerate(pairwise(cuts))
            if start <= events[0][0] and now + WINDOW < end
        ),
        None,
    )
    if split is None:
        return None
    seen = sorted((t, a) for t, a, _ in events if t <= now)
    history = [a for _, a in seen][-6:]
    history = ["<start>"] * (6 - len(history)) + history
    pairs = tuple(a + " then " + b for a, b in zip(history[::2], history[1::2], strict=True))
    future = [(t, a) for t, a, _ in events if now < t <= now + WINDOW]
    flags = (
        any(t <= now + 2 * DAY for t, _ in future),
        len(future) >= 3,
        any("final_approved" in a for _, a in future),
        any("rejected" in a for _, a in future),
        any(a == "payment handled" for _, a in future),
    )
    return split, pairs, sum(int(v) << j for j, v in enumerate(flags))


def cohorts():
    from coadapt_events import cases
    from foresight_data import PAYMENTS
    from foresight_data import ROOT as FORESIGHT
    from scaleup_transfer import DIGEST
    from scaleup_transfer import ROOT as SCALE
    from stream_data import FILES
    from stream_transfer import travel_cuts

    for name, args in [
        ("payments", (FORESIGHT / "payments.xes.gz", PAYMENTS)),
        ("domestic", (SCALE / "domestic.xes.gz", DIGEST)),
        ("travel", FILES["travel"]),
    ]:
        cuts = travel_cuts()
        rows = [r for trace in cases(*args) if (r := example(trace, cuts)) is not None]
        yield name, rows


def score(seed, name, arm, features, inverse, parts, truth):
    import torch
    from torch.nn import functional as F

    from akasha_model.risk_bound import certificate

    # Collapse repeated input prefixes to counts only for fitting. Each case
    # contributes exactly once and calibration sees no risk or test outcomes.
    train, cal, risk, test = parts
    counts = torch.zeros(len(features), 32, device="cuda")
    counts.index_add_(0, inverse[train], F.one_hot(truth[train], 32).float())
    x = torch.cat((features, features.new_ones(len(features), 1)), 1)
    w = torch.zeros(x.shape[1], 32, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.09)
    for _ in range(160):
        opt.zero_grad()
        loss = -(counts * (x @ w).log_softmax(1)).sum() + 0.3 * w[:-1].square().sum()
        loss.backward()
        opt.step()
    logits = (x @ w.detach())[inverse]
    temps = torch.tensor([0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0], device="cuda")
    z = logits[cal][None] / temps[:, None, None]
    nll = (
        -z.log_softmax(2).gather(2, truth[cal][None, :, None].expand(len(temps), -1, 1)).squeeze(2)
    )
    temp = temps[nll.mean(1).argmin()]
    conf, chosen = (logits / temp).softmax(1).max(1)
    wrong = chosen != truth
    cut, bounds = certificate(
        conf[risk].cpu().numpy(),
        wrong[risk].cpu().numpy(),
        (0.5, 0.7, 0.8, 0.9, 0.95, 0.99),
        alpha=0.05 / (3 * 3 * 2 * 2),
    )
    take = conf[test] >= cut
    mask = torch.arange(5, device="cuda")
    correct = (((chosen[test] ^ truth[test])[:, None] >> mask) & 1) == 0
    print(
        json.dumps(
            dict(
                seed=seed,
                source=name,
                arm=arm,
                n=[len(p) for p in parts],
                temperature=float(temp),
                unique=int(inverse[test].unique().numel()),
                exact=int(correct.all(1).sum()),
                fields=correct.sum(0).tolist(),
                positive=(((truth[test, None] >> mask) & 1).sum(0)).tolist(),
                brier=float((conf[test] - (~wrong[test]).float()).square().mean()),
                best=min(v[-1] for v in bounds),
                cut=cut,
                accepted=int(take.sum()),
                errors=int((take & wrong[test]).sum()),
            )
        ),
        flush=True,
    )


def main(folder):
    import torch
    from adaptive_official import SEEDS, decoders, partitions
    from align_fit import Candidate

    from akasha_model.history_fusion import trigrams

    ds = decoders(partitions(folder)["train"])
    for name, rows in cohorts():
        unique = sorted({x for _, x, _ in rows})
        lookup = {x: i for i, x in enumerate(unique)}
        indices = torch.tensor([lookup[x] for _, x, _ in rows], device="cuda")
        labels = torch.tensor([y for _, _, y in rows], device="cuda")
        parts = [
            torch.tensor([i for i, (j, _, _) in enumerate(rows) if j == s], device="cuda")
            for s in range(4)
        ]
        assert all(len(p) > 0 for p in parts)
        ids = torch.tensor([[trigrams(t, 64) for t in x] for x in unique], device="cuda")
        for seed in SEEDS:
            for base in ("small", "large"):
                net = Candidate(seed, base + "_map", ds).model
                with torch.no_grad():
                    x = net.net.encoder(ids)
                    future = net.forecast(x, 3)
                for k, extra in (("history", torch.zeros_like(future)), ("future", future)):
                    features = torch.cat((x.flatten(1), extra), 1)
                    score(seed, name, base + "_" + k, features, indices, parts, labels)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    main(Path(sys.argv[1]))
