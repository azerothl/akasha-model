"""Adapt risk coefficients from out-of-fold predictions to the deployed model."""

import numpy as np

from .relay_policy import Partial
from .stream_risk import Hierarchy

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def blend(source, local, weight):
    def mix(a, b):
        return weight * a + (1 - weight) * b

    return (
        Hierarchy(mix(source[0].field, local[0].field), mix(source[0].joint, local[0].joint)),
        Partial(mix(source[1].weights, local[1].weights)),
    )


def fit(data):
    return Hierarchy.fit(*data), Partial.fit(*data)


def adapt(source, cal):
    """Select joint and partial shrinkage separately without risk or test observations."""
    prior = fit(source)
    n = len(cal[0])
    if n < 10:
        raise ValueError("need at least ten validation dossiers")
    folds = np.random.default_rng(411).permutation(n) % 5
    error = np.zeros((len(GRID), 2))
    for k in range(5):
        val = folds == k
        local = fit(tuple(x[~val] for x in cal))
        x = tuple(v[val] for v in cal[:3])
        correct = cal[3][val]
        for j, weight in enumerate(GRID):
            h, p = blend(prior, local, weight)
            joint = h.predict(*x)[1]
            error[j, 0] += np.square(joint - correct.all(1)).sum()
            error[j, 1] += np.square(p.predict(*x) - correct).sum()
    a, b = (GRID[i] for i in error.argmin(0))
    local = fit(cal)
    return blend(prior, local, a)[0], blend(prior, local, b)[1], (a, b)
