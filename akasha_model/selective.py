"""Opt-in whole-request abstention calibrated on held-out requests."""

import math

import torch


def confidence(p):
    return p.amax(-1).amin(-1)


def calibrate(scores, coverage=0.95):
    scores = torch.as_tensor(scores).flatten()
    if not 0 < coverage <= 1 or not scores.numel() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("invalid calibration data")
    return scores.sort().values[len(scores) - math.ceil(coverage * len(scores))].item()


def abstain(p, threshold):
    if threshold is None:
        return False
    if not 0 <= threshold <= 1:
        raise ValueError("invalid confidence threshold")
    return not bool(confidence(p) >= threshold)


def agreement(p, second, threshold):
    """Require matching winners on all fields in identical caller order."""
    if p.shape != second.shape or not 0 <= threshold <= 1:
        raise ValueError("invalid shape or threshold")
    return (
        (confidence(p) >= threshold)
        & (p.argmax(-1) == second.argmax(-1)).all(-1)
        & torch.isfinite(second).all(dim=-1).all(dim=-1)
    )
