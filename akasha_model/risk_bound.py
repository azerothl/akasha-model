"""One-sided exact binomial upper bounds on a fixed calibration grid."""

import math


def upper(errors, n, alpha):
    if not 0 <= errors <= n or not 0 < alpha < 1:
        raise ValueError("invalid counts or tail probability")
    if n == errors:
        return 1.0
    # For larger cohorts the central binomial coefficients exceed float64.
    # Precompute their logarithms once and evaluate only probability terms.
    logs = None
    if n >= 512:
        total = math.lgamma(n + 1)
        logs = [total - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(errors + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(50):
        p = (lo + hi) / 2
        if logs is None:
            cdf = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(errors + 1))
        else:
            yes, no = math.log(p), math.log1p(-p)
            cdf = math.fsum(math.exp(v + i * yes + (n - i) * no) for i, v in enumerate(logs))
        if cdf > alpha:
            lo = p
        else:
            hi = p
    return hi


def certificate(confidence, wrong, grid, limit=0.05, alpha=0.05):
    # Bonferroni over a predeclared grid for one frozen predictor.
    rows = []
    for threshold in grid:
        keep = confidence >= threshold
        n = int(keep.sum())
        errors = int((keep & wrong).sum())
        rows.append((threshold, n, errors, upper(errors, n, alpha / len(grid))))
    valid = [r for r in rows if r[-1] <= limit]
    return max(valid, key=lambda r: r[1])[0] if valid else 2.0, rows
