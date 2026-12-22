"""Learn missing-value detectors without consulting the test workflow or answers."""

import json

import torch
from episode_audit import logistic, restore, subset, tuple_index
from episode_data import OUT, SEEDS, load, source_model
from episode_latency import pack
from horizon_transfer import learn, represent
from plan_memory import assess, audit, calibrate, detector, examples, tune
from refine_domains import extra
from torch.nn import functional as F

from akasha_model.coverage import field_evidence, field_risk
from akasha_model.episode import similarities
from akasha_model.iterative_memory import IterativeMemory


def views(config, data, base):
    sim, _, tuples, y = data
    opts = config[0][2].options
    labels = opts[tuples.argmax(1)]
    for field in range(5):
        removed = labels[None, :, field] == y[:, None, field]
        valid = (~removed).sum(1) >= 16
        pairs = []
        for s in (sim, sim.masked_fill(removed[..., None], -1e4)):
            with torch.no_grad():
                a, _, _, p, _, _, _ = assess(config, s, tuples, base)
                x = field_evidence(s, labels, opts[p.argmax(1)], a)
                pairs.append(x[valid])
        yield field, pairs


@torch.no_grad()
def supplement(meta, st, config, seed):
    # Source-only bank covers monetary outcomes absent from tuning workflows.
    head, idf, _ = config
    tr = meta["train"]
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randperm(len(tr["ids"]), device="cuda", generator=g)
    pos, neg = [ids[tr["labels"][ids, 3] == i] for i in (1, 0)]
    keys = torch.cat((pos[:32], neg[:96]))
    q = torch.cat((pos[32:112], neg[96:176]))

    def rep(i):
        return represent(tr["ids"][i], subset(st["train"], i), head, idf)

    opts = head[2].options
    labels = F.one_hot(tuple_index(tr["labels"][keys], opts), len(opts)).float()
    return similarities(rep(q), rep(keys)), None, labels, tr["labels"][q]


def fit(config, data, base, extra_data):
    models = []
    sim, _, tuples, y = data
    fit_data = sim[::2], None, tuples, y[::2]
    for (field, (full, missing)), (_, (other, absent)) in zip(
        views(config, fit_data, base), views(config, extra_data, base), strict=True
    ):
        x = torch.cat((full[:, field], other[:, field], missing[:, field], absent[:, field]))
        if len(x) < 4 or not torch.isfinite(x).all():
            raise ValueError("insufficient field calibration data")
        models.append(logistic(x, torch.arange(len(x), device=x.device) >= len(x) // 2))
    mu, std, w = [torch.stack(t) for t in zip(*models, strict=True)]
    assert all(torch.isfinite(t).all() for t in (mu, std, w))
    return mu, std, w[:, :-1], w[:, -1]


def main():
    meta, queries = pack()
    for b in queries:
        del b["bank"]
    groups = extra()
    for seed in SEEDS:
        st = load(OUT / f"states-{seed}.pt")
        config = learn(seed, meta, st, restore(seed, -1), True, IterativeMemory)
        m = source_model(seed)
        data = examples(groups[:4], meta, st, config, m, seed)
        base = detector(config, data)
        models = fit(config, data, base, supplement(meta, st, config, seed))
        params = dict(base=base, fields=models)
        limit, conf = tune(config, data, params)
        held = examples(groups[4:], meta, st, config, m, seed)
        cut, stats = calibrate(config, held, params, limit, conf)
        diagnostic = []
        for field, (full, missing) in views(config, held, base):
            diagnostic.append(
                [
                    len(full),
                    int((field_risk(full, models)[:, field] >= 0.5).sum()),
                    int((field_risk(missing, models)[:, field] >= 0.5).sum()),
                ]
            )
        print(
            json.dumps(
                dict(seed=seed, limit=limit, conf=conf, cut=cut, stats=stats, fields=diagnostic)
            ),
            flush=True,
        )
        audit(seed, meta, st, config, params, limit, conf, cut, queries)


if __name__ == "__main__":
    main()
