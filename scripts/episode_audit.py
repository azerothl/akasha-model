"""Cross-fit the memory and error predictor without target-domain queries."""

import json
from types import SimpleNamespace

import torch
from episode_data import OUT, SEEDS, TRAIN, UNKNOWN, load
from episode_fit import frozen
from torch.nn import functional as F

from akasha_model.adaptive_joint import finite_cutoff
from akasha_model.episode import (
    Factors,
    concept_scores,
    memory,
    similarities,
    sparse_terms,
    uncertainty,
)
from akasha_model.intent_joint import IntentJoint
from akasha_model.latent_joint import joint


def tuple_index(y, options):
    matches = (y[:, None] == options).all(-1)
    if not matches.any(1).all():
        raise ValueError("unrecognized tuple")
    return matches.long().argmax(1)


def subset(data, index):
    return {k: x[index] for k, x in data.items()}


def support_index(t, i, seed):
    # One example per source intent per round on training workflows.
    g = torch.Generator(device="cuda").manual_seed(seed)
    parts = []
    for op in range(4):
        idx = torch.where((t["domains"] == i) & (t["labels"][:, 0] == op))[0]
        parts.append(idx[torch.randperm(len(idx), device="cuda", generator=g)[:4]])
    return torch.stack(parts, 1).flatten()


def restore(seed, fold):
    cfg = load(OUT / f"head-{seed}-{fold}.pt")
    model = IntentJoint().cuda().eval()
    model.load_state_dict(cfg["net"])
    factor = Factors().cuda().eval()
    factor.load_state_dict(cfg["factors"])
    d = SimpleNamespace(options=cfg["options"], bias=cfg["bias"])
    return model, factor, d, cfg["w"]


def representation(head, state, ids, idf):
    net, factor, d, w = head
    x, delta, a = frozen(state, net, ids)
    logits, latent = factor(*x)
    p = state["p"]
    prior = joint(d, p, delta, w + a)[0]
    concepts = concept_scores(logits, d.options)
    rep = (F.normalize(sparse_terms(ids) * idf), F.normalize(x[0]), latent)
    return prior, concepts, rep


@torch.no_grad()
def episode(meta, states, key, domain, masked, draw=0):
    fold = domain if masked else -1
    train = meta["train"]
    terms = sparse_terms(train["ids"][train["domains"] != fold])
    idf = ((len(terms) + 1) / (1 + terms.sum(0))).log()
    sk = "train" if domain >= 0 else "support_" + key
    mask = meta[key]["domains"] == domain
    q = subset(meta[key], mask)
    result = []
    for seed, st in zip(SEEDS, states, strict=True):
        head = restore(seed, fold)
        d = head[2]
        si = (
            support_index(train, domain, 551 + draw)
            if domain >= 0
            else torch.arange(16 * draw, 16 * (draw + 1), device="cuda")
        )
        s = subset(meta[sk], si)
        qs = subset(st[key], mask)
        prior, concepts, r = representation(head, qs, q["ids"], idf)
        _, _, support = representation(head, subset(st[sk], si), s["ids"], idf)
        sim = similarities(r, support)
        v = qs["v0"]
        raw = v.clamp_min(1e-12).log()[:, torch.arange(5, device="cuda"), d.options].sum(-1)
        fixed = qs["p"].clamp_min(1e-12).log()[:, torch.arange(5, device="cuda"), d.options].sum(-1)
        result.append(
            dict(
                mixed=prior,
                factor=concepts,
                v0=raw,
                joint=fixed + head[3] * d.bias,
                sim=sim,
                support=tuple_index(s["labels"], d.options),
                novelty=1 - (r[0] @ F.normalize(terms * idf).T).amax(1),
            )
        )
    return {
        **{k: torch.stack([item[k] for item in result]) for k in result[0]},
        "label": tuple_index(q["labels"], d.options),
        "options": d.options,
    }


def blend(ep):
    # Fixed geometric mixture. Preserve joint dependencies as well as factor evidence.
    return 0.5 * (ep["mixed"] + ep["factor"])


def recall(ep, n, w, arm="memory"):
    y = ep["support"][:, :n]
    if arm == "shuffled":
        y = y.roll(1, 1)
    sim = ep["sim"][:, :, :n]
    x = blend(ep)
    if arm == "lexical":
        x = ep["v0"]
        w = w * torch.tensor([1, 0, 0, 0, 0, 1], device=w.device)
    return torch.stack([memory(a, b, c, w) for a, b, c in zip(x, sim, y, strict=True)])


def fit_memory(episodes, lexical=False):
    w = torch.tensor([8.0, 1.0, 0.5, 0.5, 0.5, 1.0], device="cuda", requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.15)
    for _ in range(80):
        loss = 0.0
        for ep in episodes:
            for n in (4, 16):
                p = recall(ep, n, w, "lexical" if lexical else "memory")[:, ::3]
                idx = ep["label"][::3][None, :, None].expand(len(p), -1, 1)
                loss = loss - p.gather(2, idx).clamp_min(1e-9).log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach()


def features(ep, p, n):
    x = uncertainty(p)
    scope = ep["sim"][:, :, :n, 0].amax(-1).mean(0) if n else torch.zeros_like(x[:, 0])
    return torch.cat((x, ep["novelty"].mean(0)[:, None], scope[:, None]), 1)


def candidate(ep, n, w):
    return recall(ep, n, w) if n else blend(ep).softmax(-1)


def calibrate(episodes, n, w, hard=False):
    rows = []
    for ep in episodes:
        p = candidate(ep, n, w)
        errors = p.mean(0).argmax(-1) != ep["label"]
        rows.append((features(ep, p, n)[1::3], errors[1::3]))
    x, y = [torch.cat(items) for items in zip(*rows, strict=True)]
    # Cost-sensitive alternative doubles the weight of confident errors.
    importance = 1 + (y & (x[:, 0] < 0.2)).float() if hard else None
    return logistic(x, y, importance)


def logistic(x, y, importance=None):
    mu = x.mean(0)
    std = x.std(0).clamp_min(0.02)
    a = torch.zeros(x.shape[1] + 1, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([a], max_iter=40, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = (x - mu) / std @ a[:-1] + a[-1]
        loss = (
            F.binary_cross_entropy_with_logits(z, y.float(), weight=importance)
            + 0.01 * a[:-1].square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return mu, std, a.detach()


def risk(ep, p, n, params):
    mu, std, a = params
    return ((features(ep, p, n) - mu) / std @ a[:-1] + a[-1]).sigmoid()


def fit_detector(known, hidden):
    # A withheld domain, rather than a prediction mistake, is the target.
    x, y = [], []
    for examples, target in ((known, 0), (hidden, 1)):
        for ep in examples:
            f = features(ep, blend(ep).softmax(-1), 0)[1::3]
            x.append(f)
            y.append(f.new_full((len(f),), target))
    x, y = torch.cat(x), torch.cat(y)
    # Hard negatives are familiar-domain texts with little lexical overlap.
    importance = 1 + ((y == 0) & (x[:, 5] > x[y == 0, 5].quantile(0.8))).float()
    params = logistic(x, y, importance)
    scores = torch.cat([risk(e, blend(e).softmax(-1), 0, params)[2::3] for e in known])
    return params, finite_cutoff(scores, 0.9)


def summary(ep, config):
    labels = ep["label"]
    out = {}
    for arm in ("v0", "joint", "mixed", "factor"):
        out[arm] = ep[arm].softmax(-1)
    for n in (0, 4, 16):
        out[f"context{n}"] = candidate(ep, n, config["weights"])
        if n:
            for arm in ("lexical", "shuffled"):
                out[f"{arm}{n}"] = recall(
                    ep, n, config["baseline"] if arm == "lexical" else config["weights"], arm
                )
    detector, threshold = config["detector"]
    shift = risk(ep, out["context0"], 0, detector)
    novel = shift > threshold
    result = {"detection": {"flagged": int(novel.sum()), "scores": shift.tolist()}}
    for arm, p in out.items():
        avg = p.mean(0)
        pred = avg.argmax(-1)
        ok = pred == labels
        row = dict(
            hits=int(ok.sum()),
            n=len(ok),
            field=float((ep["options"][pred] == ep["options"][labels]).float().mean()),
            single=float((p.argmax(-1) == labels).float().mean()),
        )
        if arm.startswith("context"):
            n = int(arm[7:])
            estimate = risk(ep, p, n, config[n]["params"])
            keep = estimate <= config[n]["cut"]
            # Require demonstrations for flagged domains, use the base path elsewhere.
            use = novel if n else torch.zeros_like(novel)
            base = out["context0"]
            base_ok = base.mean(0).argmax(-1) == labels
            safe = (risk(ep, base, 0, config[0]["params"]) <= config[0]["cut"]) & ~novel
            accepted = torch.where(use, keep, safe)
            success = torch.where(use, ok, base_ok)
            row["gated"] = [
                int(accepted.sum()),
                int((accepted & success).sum()),
                int(success.sum()),
            ]
            for mode in ("known", "hard"):
                values = risk(ep, p, n, config[n][mode])
                accepted = values <= config[n][mode + "_cut"]
                row[mode] = [
                    int(accepted.sum()),
                    int((ok & accepted).sum()),
                    float(((values - (~ok).float()) ** 2).mean()),
                ]
            row.update(
                kept=int(keep.sum()),
                correct=int((ok & keep).sum()),
                brier=float(((estimate - (~ok).float()) ** 2).mean()),
                risk=float(estimate.mean()),
                raw_brier=float((avg.max(1).values - ok.float()).square().mean()),
            )
        result[arm] = row
    return result


def main():
    meta = load(OUT / "meta.pt")
    states = [load(OUT / f"states-{s}.pt") for s in SEEDS]
    known = [
        episode(meta, states, "validation", i, False, draw)
        for draw in range(4)
        for i in range(len(TRAIN))
    ]
    hidden = [
        episode(meta, states, "validation", i, True, draw)
        for draw in range(4)
        for i in range(len(TRAIN))
    ]
    w = fit_memory(hidden)
    config = dict(weights=w, baseline=fit_memory(hidden, True))
    for n in (0, 4, 16):
        params = calibrate(known + hidden, n, w)
        risks = torch.cat([risk(e, candidate(e, n, w), n, params)[2::3] for e in known])
        # Do not keep a predicted majority-error case just to meet a coverage target.
        config[n] = dict(params=params, cut=finite_cutoff(risks, 0.8).clamp_max(0.5))
        for mode, examples in (("known", known), ("hard", known + hidden)):
            alt = calibrate(examples, n, w, hard=mode == "hard")
            ref = torch.cat([risk(e, candidate(e, n, w), n, alt)[2::3] for e in known])
            config[n][mode] = alt
            config[n][mode + "_cut"] = finite_cutoff(ref, 0.8).clamp_max(0.5)
    config["detector"] = fit_detector(known[: len(TRAIN)], hidden[: len(TRAIN)])
    torch.save(config, OUT / "memory.pt")
    print(
        json.dumps(
            dict(
                weights=w.tolist(),
                baseline=config["baseline"].tolist(),
                cuts=[float(config[n]["cut"]) for n in (0, 4, 16)],
            )
        ),
        flush=True,
    )
    for domain, key in enumerate(TRAIN):
        print(
            json.dumps(
                dict(
                    suite=key, results=summary(episode(meta, states, "test", domain, False), config)
                )
            ),
            flush=True,
        )
    for draw in range(10):
        for key in UNKNOWN:
            print(
                json.dumps(
                    dict(
                        suite=key,
                        draw=draw,
                        results=summary(episode(meta, states, key, -1, False, draw), config),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
