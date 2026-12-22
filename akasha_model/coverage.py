"""Query-dependent support requirements for the five CLINC decision fields."""

import torch


def field_evidence(sim, labels, proposal, margins):
    same = proposal[:, None, :] == labels[None, :, :]
    score = sim[:, :, 0, None].expand_as(same)
    positive = score.masked_fill(~same, -1e4).topk(3, dim=1).values.transpose(1, 2).clamp_min(0)
    other = score.masked_fill(same, -1e4).amax(1).clamp_min(0)
    confidence = margins.gather(2, proposal[..., None]).squeeze(-1)
    agreement = (same.float() * score.softmax(1)).sum(1)
    return torch.cat(
        (positive, torch.stack((other, positive[:, :, 0] - other, confidence, agreement), 2)), 2
    )


def field_risk(features, params):
    mu, std, weight, bias = params
    return (((features - mu) / std * weight).sum(-1) + bias).sigmoid()
