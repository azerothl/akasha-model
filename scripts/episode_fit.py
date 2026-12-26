"""Rotate entire excluded domains, sharing only the pre-CLINC source checkpoint."""

import torch
from adaptive_official import OUT as OLD
from adaptive_transfer import STEPS, train_head
from episode_data import OUT, SEEDS, TRAIN, load, splits

from akasha_model.coherent import JointDecoder
from akasha_model.episode import Factors
from akasha_model.intent_joint import IntentJoint


def frozen(states, model, ids):
    p, z, c = [states[k] for k in ("p", "z", "c")]
    h = model.encode(ids)
    delta, a = model.net(p, z, c + h)
    return (h, c, z), delta, a


def fit(seed, fold, rows, meta, states, aux):
    keep = meta["domains"] != fold
    d = JointDecoder([r for r, k in zip(rows, keep.tolist(), strict=True) if k], "cuda")
    domains = meta["domains"][keep]
    ids = meta["ids"][keep]
    y = meta["labels"][keep]
    data = {k: t[keep] for k, t in states.items()}
    cfg = load(OLD / f"intent-{seed}.pt")
    w = cfg["weight"]
    torch.manual_seed(seed)
    if fold < 0:
        model = IntentJoint().cuda()
        model.load_state_dict(cfg["net"])
        model.eval()
    else:
        # Never initialize a masked fit with the all-domain intent network.
        schedule = torch.randint(len(y), (STEPS, 100), device="cuda")
        model, _ = train_head(
            seed, d, tuple(data[k] for k in ("p", "z", "c")), ids, y, aux, w, schedule, 1.0
        )
    with torch.no_grad():
        features, _, _ = frozen(data, model, ids)
    torch.manual_seed(seed)
    factor = Factors().cuda()
    opt = torch.optim.AdamW(factor.parameters(), lr=0.003, fused=True)
    pools = [torch.where(domains != i)[0] for i in range(len(TRAIN)) if i != fold]
    for step in range(160):
        pool = pools[step % len(pools)]
        idx = pool[torch.randint(len(pool), (100,), device="cuda")]
        loss = factor.loss([v[idx] for v in features], y[idx], domains[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(
        dict(
            net=model.state_dict(), factors=factor.state_dict(), bias=d.bias, options=d.options, w=w
        ),
        OUT / f"head-{seed}-{fold}.pt",
    )
    print(seed, fold, len(y), flush=True)


def main():
    rows, _ = splits()
    meta = load(OUT / "meta.pt")["train"]
    aux = load(OUT / "aux.pt")
    for seed in SEEDS:
        states = load(OUT / f"states-{seed}.pt")["train"]
        for fold in (-1, *range(len(TRAIN))):
            fit(seed, fold, rows["train"], meta, states, aux)


if __name__ == "__main__":
    main()
