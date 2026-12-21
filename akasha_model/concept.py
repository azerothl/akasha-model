"""Filter-first routing with residual concepts for linked decisions."""

import torch
from torch.nn import functional as F

from .balanced import Balanced
from .hybrid_codes import Generator


class Concept(Balanced):
    reference = 1
    balance_weight = 0.0
    costs = (0.025, 0.0, 0.015)

    def __init__(self, base, *, authorization=False):
        super().__init__(base, authorization=authorization)
        self.generator = Generator(base.encoder.config.hidden_size, continuous=False)
        self.register_buffer("calibration", torch.tensor([1.0, 0.0]))

    def start(self, b, fields, views):
        x, c, route, risk, gain, hazard = self.controls(b, fields, views)
        # Compare alternatives to the filter. Fast additionally needs low absolute risk.
        safe = risk[..., 0].sigmoid() < 0.05
        fast = safe & (gain[..., 0] >= -0.01)
        deep = gain[..., 2] > 0.025
        eligible = torch.stack([fast, torch.ones_like(fast), deep], -1)
        route = route.masked_fill(~eligible, -1e4)
        score = hazard * self.calibration[0] + self.calibration[1] if self.authorization else risk
        return x, c, route, score

    def training_outputs(self, b, x, c):
        fast = self.exit_logits(b, x, c, 0)
        filtered, codes = self.concept_logits(b, x, c, 1)
        deep, detail = self.concept_logits(b, x, c, 2)
        supervision = self.generator.supervision(codes, b) + self.generator.supervision(detail, b)
        return torch.stack([fast, filtered, deep], 1), 0.05 * supervision

    def calibrate(self, logits, bad):
        # Smoothed logistic recalibration of the selected exit on unseen cases.
        logits, bad = logits.detach().double().cpu(), bad.detach().double().cpu()
        params = torch.tensor([1.0, 0.0], dtype=torch.double, requires_grad=True)
        opt = torch.optim.LBFGS([params], max_iter=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                logits * params[0] + params[1], bad, reduction="sum"
            )
            loss = loss + 0.5 * ((params[0] - 1).square() + 0.1 * params[1].square())
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            self.calibration.copy_(params)
