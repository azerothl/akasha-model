"""Tied cell-digit messages for ordering Sudoku branches."""

import torch
from torch import nn
from torch.nn import functional as F

from .puzzle import UNITS


def digits(board):
    return [0 if c == "." else int(c) for c in board]


class Refiner(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        groups = torch.tensor([sorted(u) for u in UNITS]).reshape(3, 9, 9)
        self.register_buffer("groups", groups)
        self.register_buffer("inverse", groups.flatten(1).argsort(1))
        self.update = nn.Sequential(
            nn.Linear(width + 5, width), nn.SiLU(), nn.Linear(width, width), nn.Tanh()
        )
        self.read = nn.Linear(width, 1)

    def totals(self, p):
        # Sum over the three units incident to each cell, separately per digit.
        return (
            p[:, self.groups]
            .sum(3)
            .repeat_interleave(9, dim=2)[:, torch.arange(3, device=p.device)[:, None], self.inverse]
        )

    def forward(self, board, rounds=4):
        if rounds < 1:
            raise ValueError("positive refinement budget required")
        d = torch.arange(1, 10, device=board.device)
        clues = board.unsqueeze(-1) == d
        allowed = clues | ((board.unsqueeze(-1) == 0) & (self.totals(clues.float()).sum(1) == 0))
        logits = torch.zeros_like(allowed, dtype=torch.float).masked_fill(~allowed, -1e4)
        h = logits.new_zeros(*logits.shape, self.read.in_features)
        history = []
        for _ in range(rounds):
            p = logits.softmax(-1) * allowed
            other = (self.totals(p) - p[:, None]).clamp_min(0)
            # Probability that all competing cells leave this digit available.
            log_free = torch.log1p(-p.clamp_max(0.9999))
            empty = (self.totals(log_free) - log_free[:, None]).exp()
            msg = torch.stack(
                (p, other.amin(1), other.mean(1), empty.amax(1), empty.mean(1)), dim=-1
            )
            h = h + self.update(torch.cat((h, msg), dim=-1))
            logits = self.read(h).squeeze(-1).masked_fill(~allowed, -1e4)
            history.append(logits)
        return history


def fit_refiner(puzzles, seed, device):
    torch.manual_seed(seed)
    m = Refiner().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.015)
    boards = torch.tensor([digits(b) for b, _ in puzzles], device=device)
    target = torch.tensor([digits(a) for _, a in puzzles], device=device) - 1
    target = target.masked_fill(boards != 0, -100)
    for _ in range(160):
        history = m(boards)
        loss = sum(F.cross_entropy(x.transpose(1, 2), target) for x in history) / len(history)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return m.eval()


@torch.inference_mode()
def ranker(model, rounds, *, graph=False):
    """Single-thread scorer with an optional fixed-shape CUDA replay."""
    device = next(model.parameters()).device
    x = torch.zeros(1, 81, device=device, dtype=torch.long)

    def forward():
        return model(x, rounds)[-1][0].softmax(-1)

    if graph:
        if device.type != "cuda":
            raise ValueError("CUDA required for replay")
        with torch.cuda.device(device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward()
            stream.synchronize()
            replay = torch.cuda.CUDAGraph()
            with torch.cuda.graph(replay, stream=stream):
                output = forward()

    @torch.inference_mode()
    def rank(board, i):
        x.copy_(torch.tensor([digits(board)]), non_blocking=True)
        if graph:
            replay.replay()
            return output[i].tolist()
        return forward()[i].tolist()

    return rank
