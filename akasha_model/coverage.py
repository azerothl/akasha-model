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


def combination_features(sim, labels, fields, proposal):
    """Compare support for complete assignments with their weakest marginal."""
    score = sim[..., 0]
    features = [score.topk(3).values]
    for candidate in (fields.argmax(-1), proposal):
        match = labels[None] == candidate[:, None]
        marginal = score[..., None].masked_fill(~match, -1e4).amax(1).clamp_min(0)
        joint = score.masked_fill(~match.all(2), -1e4).amax(1).clamp_min(0)
        weak = marginal.amin(1)
        near = score.masked_fill(match.sum(2) != 4, -1e4).amax(1).clamp_min(0)
        features.append(torch.stack((joint, weak, weak - joint, near, near - joint), 1))
    return torch.cat(features, 1)
