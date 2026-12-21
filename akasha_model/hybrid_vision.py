"""Parameter-free soft family routing on the shared, unchanged controller."""

import torch

from .vision import DoomScorerV2


class RoutedController(DoomScorerV2):
    def _forward(self, observations, option_ids, capture):
        logits, value, trace = super()._forward(observations, option_ids, capture)
        if option_ids is None or self.options.num_embeddings != 12:
            raise ValueError("routing requires the joint controller and explicit ids")
        # Turn, advance/retreat, strafe, attack, vertical, horizontal, toggle.
        groups = option_ids.new_tensor([0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6])[option_ids]
        mask = groups.unsqueeze(-1) == groups.unsqueeze(-2)
        scores = logits.unsqueeze(-2).masked_fill(~mask, -torch.inf)
        family = scores.logsumexp(-1) - mask.sum(-1).float().log()
        routed = logits + 0.25 * family
        if capture:
            trace.update(logits_matrix=routed.detach(), probabilities=routed.detach().softmax(-1))
        return routed, value, trace
