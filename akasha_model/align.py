"""Transfer the other encoder's trajectory forecast without a second encoder at inference."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def align_predictor(student, donor, pairs, ridge=0.25):
    """Fit one shared map on normalized segment states and fold it into the first projection."""
    if ridge <= 0:
        raise ValueError("the ridge penalty must be positive")
    src, dst = student.net.first.project, donor.net.first.project
    if src[0].eps != dst[0].eps:
        raise ValueError("layer normalization must agree")
    size = src[1].in_features // 3
    eye = torch.eye(size, device=src[1].weight.device, dtype=torch.float64)
    xx, xy = ridge * eye, torch.zeros_like(eye)
    samples = 0

    def normalized(seq):
        if seq.shape[-2:] != (3, size):
            raise ValueError("expected three context states per history")
        return F.layer_norm(seq.flatten(-2), (3 * size,), eps=src[0].eps).reshape(-1, size).double()

    for left, right in pairs:
        if left.shape != right.shape:
            raise ValueError("expected paired encoder states")
        x, y = normalized(left), normalized(right)
        xx.addmm_(x.T, x)
        xy.addmm_(x.T, y)
        samples += len(x)
    if not samples:
        raise ValueError("empty alignment data")
    matrix = torch.linalg.solve(xx, xy).to(src[1].weight)
    # The donor affine normalization follows the learned map. Fold both
    # scale and offset into its linear layer, preserving the original graph.
    weight = (dst[1].weight * dst[0].weight).reshape(-1, 3, size)
    src[0].weight.fill_(1)
    src[0].bias.zero_()
    src[1].weight.copy_((weight @ matrix.T).flatten(1))
    src[1].bias.copy_(dst[1].bias + dst[1].weight @ dst[0].bias)
    src[3].load_state_dict(dst[3].state_dict())
    student.tail.load_state_dict(donor.tail.state_dict())
    student.transition.load_state_dict(donor.transition.state_dict())
    return matrix
