"""Train a native student from E5 phrase vectors, then specialize two adapters."""

import torch
from semantic_data import VIEWS, embed
from torch.nn import functional as F

from akasha_model.compact_world import ClauseEncoder, grams

EXTRA = [
    (
        "not verified",
        "already verified",
        "not approved",
        "already approved",
        "not blocked",
        "currently blocked",
    ),
    ("pas vérifié", "bien vérifié", "pas approuvé", "déjà approuvé", "pas bloqué", "accès bloqué"),
    (
        "verification incomplete",
        "verification done",
        "approval pending",
        "approval granted",
        "not restricted",
        "restricted",
    ),
    (
        "contrôle incomplet",
        "contrôle effectué",
        "accord attendu",
        "accord donné",
        "accès libre",
        "accès interdit",
    ),
]
NEGATED = (
    "not yet verified",
    "successfully verified",
    "not yet approved",
    "fully approved",
    "no longer blocked",
    "still blocked",
)


def encode(rows):
    return torch.tensor(
        [
            [grams(w) for w in r["context"]["utterance"].split(". ", 1)[1].split(" / ")]
            for r in rows
        ],
        device="cuda",
    )


def training_data():
    texts = [w for view in VIEWS[:4] + EXTRA for w in view]
    assert set(texts).isdisjoint(w for view in VIEWS[4:] + [NEGATED] for w in view)
    teacher = embed(texts)
    return torch.tensor([grams(w) for w in texts], device="cuda"), torch.stack(
        [teacher[w] for w in texts]
    )


def student(ids, target):
    net = ClauseEncoder().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, fused=True)
    label = torch.arange(len(ids), device=ids.device) % 6
    prototypes = F.normalize(target.reshape(-1, 6, 384).mean(0), dim=-1)
    for _ in range(240):
        pred = net(ids)
        loss = (
            1
            - (pred * target).sum(1).mean()
            + 0.1 * F.cross_entropy(pred @ prototypes.T / 0.04, label)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.state_dict()
