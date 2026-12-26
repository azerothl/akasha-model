"""Experimental joint inference over a fixed five-question workflow."""

import itertools

import torch


def signature(row):
    return tuple(
        (
            q["id"],
            q["type"],
            tuple(v["name"] for v in q.get("options", [])),
            tuple(q.get("levels", [])),
        )
        for q in row["questions"]
    )


class JointDecoder:
    """Learn smoothed pair associations with full support for unseen tuples."""

    def __init__(self, rows, device):
        self.schema = signature(rows[0])
        if len(self.schema) != 5 or any(signature(r) != self.schema for r in rows):
            raise ValueError("expected a single ordered workflow")
        widths = [len(q["target"]) for q in rows[0]["questions"]]
        self.options = torch.cartesian_prod(*(torch.arange(w, device=device) for w in widths))
        y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows], device=device)
        self.bias = torch.zeros(len(self.options), device=device)
        for i, j in itertools.combinations(range(5), 2):
            a, b = widths[i], widths[j]
            n = torch.bincount(y[:, i] * b + y[:, j], minlength=a * b).reshape(a, b).float()
            marginal = (n.sum(1, keepdim=True) + 1) * (n.sum(0, keepdim=True) + 1)
            independent = marginal / marginal.sum()
            ratio = (n + 32 * independent) / ((len(rows) + 32) * independent)
            self.bias += ratio.log()[self.options[:, i], self.options[:, j]]

    def scores(self, p):
        fields = torch.arange(5, device=p.device)
        return p.clamp_min(1e-12).log()[:, fields, self.options].sum(-1)

    def decode(self, scores, weight):
        joint = scores + weight * self.bias
        mass, index = joint.softmax(-1).max(-1)
        return self.options[index], mass


def fit_success(mass, correct):
    """Regularized logistic calibration on validation outcomes only."""
    x = mass.double().clamp(1e-7, 1 - 1e-7).logit()
    X = torch.stack([x - x.mean(), torch.ones_like(x)], 1)
    w = x.new_tensor([1.0, -2.0])
    prior = w.clone()
    for _ in range(15):
        p = (X @ w).sigmoid()
        gradient = X.T @ (p - correct.double()) + 2 * (w - prior)
        hessian = X.T @ ((p * (1 - p))[:, None] * X) + 2 * torch.eye(2, device=x.device)
        w = w - torch.linalg.solve(hessian, gradient)
    return torch.stack([w[0], w[1] - w[0] * x.mean()]).float()


def error_risk(mass, params):
    return (-params[0] * mass.clamp(1e-7, 1 - 1e-7).logit() - params[1]).sigmoid()
