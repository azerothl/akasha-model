"""Check support completeness and roll back unsupported field changes."""

import torch
from torch.nn import functional as F

from .composition import independent


def support_features(sim, lex, initial, options):
    top = sim[:, :, 0].topk(4).values
    field = options[lex.argmax(1)]
    support = initial.gather(2, field[:, :, None]).squeeze(2)
    return torch.cat(
        (
            top,
            top[:, :1] - top[:, 1:2],
            sim.amax(1)[:, 1:],
            lex.topk(2).values,
            support.mean(1, keepdim=True),
            support.amin(1, keepdim=True),
        ),
        1,
    )


def rollback(initial, proposal, reference):
    # Score the proposed winner against frozen retrieval evidence.
    old = initial.argmax(-1)
    new = proposal.argmax(-1)
    eligible = (initial.amax(-1) < 0.80) & (old != new)
    evidence = 0.5 * (initial + reference)
    before = evidence.gather(-1, old[..., None]).squeeze(-1)
    after = evidence.gather(-1, new[..., None]).squeeze(-1)
    keep = eligible & (after > before)
    return torch.where(keep[..., None], proposal, initial), eligible, keep


def decide(net, sim, tuples, options, lex, params):
    labels = F.one_hot(options[tuples.argmax(1)], 4).float()
    initial = net.fields(sim, labels)[0]
    _, proposal, _ = net(sim, labels, options, lex)
    reference = (lex @ F.one_hot(options, 4).float().flatten(1)).reshape(-1, 5, 4)
    selected, attempts, accepted = rollback(initial, proposal, reference)
    features = support_features(sim, lex, initial, options)
    mean, std, w = params
    missing = (((features - mean) / std) @ w[:-1] + w[-1]).sigmoid()
    fields = independent(selected, options)
    # Retain lexical votes when confident and no support gap is detected.
    chosen = torch.where(((lex.amax(1) >= 0.5) & (missing < 0.5))[:, None], lex, fields)
    return initial, proposal, selected, chosen, missing, attempts, accepted


def release_cut(full_cut, stress_errors):
    """Veto an otherwise eligible threshold after false accepts on removed support."""
    return 2.0 if stress_errors else full_cut
