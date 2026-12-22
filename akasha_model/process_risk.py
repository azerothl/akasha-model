"""Share confidence features between processes, retaining separate risk budgets."""

import numpy as np

from .risk_bound import certificate
from .stream_risk import _fit, _predict

GRID = (0.8, 0.9, 0.95, 0.98)


def process_features(x, index, count):
    if not 0 <= index < count:
        raise ValueError("unrecognized process")
    z = np.column_stack((np.ones(len(x)), x))
    effects = np.zeros((len(x), count, z.shape[1]))
    effects[:, index] = z
    return np.column_stack((z, effects.reshape(len(z), -1)))


def qualify(domains):
    """Fit on calibration only and return one local threshold for each domain."""
    names = tuple(domains)

    def split(k, part):
        x, y = domains[k][part]
        return process_features(x, names.index(k), len(names)), y

    x, y = zip(*(split(k, 0) for k in names), strict=True)
    coef = _fit(np.concatenate(x), np.concatenate(y))
    result = {}
    for k in names:
        x, y = split(k, 1)
        cutoff, bounds = certificate(_predict(x, coef), ~y, GRID, alpha=0.05 / len(names))
        result[k] = (cutoff, bounds)
    return coef, result


def predict_process(features, coef, index, count):
    return _predict(process_features(features, index, count), coef)
