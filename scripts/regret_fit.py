"""Fit semantic corrections, future utility residuals and regret on training cases."""

import argparse
from pathlib import Path

import torch
from adaptive_official import components
from compact_fit import NEGATED, encode
from episode_data import SEEDS, load
from semantic_data import VIEWS, datasets, variants
from semantic_fit import batches, cache, flags
from torch.nn import functional as F
from utility_fit import ROUTER, STATUS, corpus
from utility_stress import FRESH

from akasha_model.case_world import PLANS, returns
from akasha_model.compact_world import ClauseEncoder, grams
from akasha_model.regret import RegretWorld, SeparateConflict
from akasha_model.utility_world import BUDGETS, UtilityWorld

OUT = Path("runs/regret")
FRENCH = [
    (
        "identité à vérifier",
        "identité confirmée",
        "accord en cours",
        "accord signé",
        "dossier ouvert",
        "dossier gelé",
    ),
    (
        "justificatif non contrôlé",
        "justificatif contrôlé",
        "sans autorisation",
        "autorisation validée",
        "accès rétabli",
        "accès suspendu",
    ),
    (
        "contrôle à réaliser",
        "contrôle achevé",
        "validation en attente",
        "autorisation obtenue",
        "opération possible",
        "opération interdite",
    ),
    (
        "pièces à examiner",
        "pièces vérifiées",
        "consentement requis",
        "consentement accordé",
        "aucun blocage",
        "blocage actif",
    ),
    (
        "contrôle en attente",
        "dossier vérifié",
        "autorisation manquante",
        "demande approuvée",
        "opération autorisée",
        "demande bloquée",
    ),
]
CORRECTIONS = (" puis ", " rectifié en ", " ensuite ", " correction ", " then ", " now ", " ahora ")


def examples():
    phrases, _, conflicts = corpus()
    phrases.extend(w for view in FRENCH for w in view)
    updates = []
    for view in STATUS + FRENCH:
        for i, new in enumerate(view):
            old = view[i ^ 1]
            updates.extend((old + join + new, i) for join in CORRECTIONS)
            conflicts.extend(old + join + new for join in (" et ", " mais aussi ", " and "))
    held = {s for view in VIEWS[4:] + [NEGATED] + ROUTER + FRESH for s in view}
    assert held.isdisjoint(phrases)

    def pack(texts):
        return torch.tensor([grams(s) for s in texts], device="cuda")

    return (
        pack(phrases),
        pack([s for s, _ in updates]),
        torch.tensor([i for _, i in updates], device="cuda"),
        pack(conflicts),
    )


def initialize(tasks, seed, keys):
    net = RegretWorld(tasks).cuda()
    checkpoint = load(Path("runs/utility") / f"utility-{seed}.pt")
    assert set(checkpoint) == set(UtilityWorld(tasks).state_dict())
    net.load_state_dict(checkpoint, strict=False)
    stable = ClauseEncoder().cuda()
    old = load(Path("runs/compact") / f"split-{seed}.pt")
    stable.load_state_dict(
        {k.removeprefix("encoder."): v for k, v in old.items() if k.startswith("encoder.")}
    )
    with torch.no_grad():
        net.keys.copy_(keys[:48])
        net.stable.copy_(stable(net.keys))
        net.anchors.copy_(F.normalize(net.stable.reshape(-1, 6, 384).mean(0), dim=-1))
    return net.requires_grad_(False).eval()


def fit_semantics(net, data):
    words, updates, labels, conflicts = data
    params = [
        p for layer in (net.encoder, net.uncertain) for p in layer.requires_grad_(True).parameters()
    ]
    opt = torch.optim.AdamW(params, lr=0.005, fused=True)
    for _ in range(600):
        a, b, d = [
            torch.randint(len(x), (n,), device="cuda")
            for x, n in zip((words, updates, conflicts), (96, 96, 64), strict=True)
        ]
        x = torch.cat((words[a], updates[b], conflicts[d]))
        target = torch.cat((a % 6, labels[b]))
        code = net.plastic(x)
        score = code @ net.anchors.T / 0.04
        same = (target[:, None] == target).float()
        pair = code[: len(target)] @ code[: len(target)].T / 0.1
        loss = F.cross_entropy(score[: len(target)], target) + 0.15 * F.cross_entropy(
            pair, same / same.sum(1, keepdim=True)
        )
        loss = loss + F.binary_cross_entropy_with_logits(
            net.uncertain(code).flatten(),
            (torch.arange(len(x), device="cuda") >= len(target)).float(),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.requires_grad_(False)


@torch.no_grad()
def training(net, m):
    rows, y, _, _ = datasets()
    states = flags(rows)
    groups = []
    for j, words in enumerate([VIEWS[0], *ROUTER, *FRENCH[:2]]):
        group = variants(rows, 30 + j, words)
        context = cache(m, batches(group))[2]
        ids = encode(group)
        for rate in (0.0, 0.35):
            noisy = ids.masked_fill(torch.rand(ids.shape, device="cuda") < rate, 0)
            h, conflict, known = net.read_memory(noisy, context)
            groups.append((h, conflict, known, states, returns(y)))
    return tuple(torch.cat(t) for t in zip(*groups, strict=True))


def fit_policy(net, data):
    h, conflict, known, states, reward = data
    plans = torch.tensor(PLANS, device="cuda")
    # Disjoint underlying dossiers for outcome fitting and budget selection.
    indices = torch.arange(len(h), device="cuda")
    first = indices[indices % 2 == 0]
    if not isinstance(net, SeparateConflict):
        opt = torch.optim.AdamW(net.effect.requires_grad_(True).parameters(), lr=0.003, fused=True)
        for _ in range(180):
            i = first[torch.randint(len(first), (64,), device="cuda")]
            ids = torch.randint(16, (len(i), 4), device="cuda")
            loss = F.smooth_l1_loss(net.outcomes(h[i], ids, plans), reward[i].gather(1, ids))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.requires_grad_(False)
    with torch.no_grad():
        h, conflict, known, states, reward = [x[1::2] for x in data]
        rank, _ = UtilityWorld.route(net, h, states, plans)
        actions = torch.stack(
            [rank.argmax(1)] + [net.simulate(h, rank, plans, k) for k in BUDGETS[1:]], 1
        )
        value = reward.gather(1, actions)
        diff = value[:, 1:] - value[:, :1]
        bad = (value < reward.amax(1, keepdim=True)).float()
    opt = torch.optim.AdamW(net.regret.requires_grad_(True).parameters(), lr=0.003, fused=True)
    for _ in range(400):
        i = torch.randint(len(h), (192,), device="cuda")
        gain, loss, error = net.risks(h[i], rank[i], conflict[i], known[i])
        objective = (
            F.mse_loss(gain, diff[i].relu())
            + F.mse_loss(loss, (-diff[i]).relu())
            + F.binary_cross_entropy_with_logits(error, bad[i])
        )
        opt.zero_grad()
        objective.backward()
        opt.step()
    net.requires_grad_(False)


def fit_cues(net, data):
    words, updates, _, conflicts = data
    opt = torch.optim.AdamW(
        [net.cues.weight.requires_grad_(True), net.bias.requires_grad_(True)], lr=0.05, fused=True
    )
    for _ in range(300):
        x = torch.cat(
            [
                t[torch.randint(len(t), (n,), device="cuda")]
                for t, n in zip((words, updates, conflicts), (96, 96, 64), strict=True)
            ]
        )
        logits = net.conflict_logits(x, None)
        y = (torch.arange(len(x), device="cuda") >= 192).float()
        loss = (
            F.binary_cross_entropy_with_logits(logits, y) + 0.01 * net.cues.weight.square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.requires_grad_(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--separate", action="store_true")
    args = parser.parse_args()
    tag = "separate" if args.separate else "regret"
    OUT.mkdir(exist_ok=True, parents=True)
    data = examples()
    print([len(x) for x in data])
    for seed in SEEDS:
        _, m, _, _, tasks = components(seed)
        torch.manual_seed(seed)
        if args.separate:
            net = SeparateConflict(tasks).cuda().eval()
            existing = load(OUT / f"regret-{seed}.pt")
            assert set(existing) == set(RegretWorld(tasks).state_dict())
            net.load_state_dict(existing, strict=False)
            fit_cues(net, data)
            # Keep the frozen dynamics and reinitialize only the risk estimator.
            net.regret.load_state_dict(RegretWorld(tasks).regret.state_dict())
        else:
            net = initialize(tasks, seed, data[0])
            fit_semantics(net, data)
        fit_policy(net, training(net, m))
        torch.save(net.state_dict(), OUT / f"{tag}-{seed}.pt")
        print(seed, flush=True)


if __name__ == "__main__":
    main()
