"""500 updates per trial, 200 samples per update, 137 byte positions per sample."""

import torch
from continuous_fit import SEEDS
from scale_data import ROOT
from torch.nn import functional as F

from akasha_model.balanced import Balanced
from akasha_model.decision import DecisionModel, TinyEncoder


def base():
    return DecisionModel(
        TinyEncoder(hidden_size=32, layers=1, max_len=384, dropout=0.0),
        head_layers=0,
        option_pooling="marker_span_mean",
    )


def indices(size, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.cat([torch.randperm(size, generator=g) for _ in range(100000 // size)]).reshape(
        500, 200
    )


def main():
    data, fixed = torch.load(ROOT / "choices.pt", map_location="cuda", weights_only=True)
    for size in (20000, 100000):
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = Balanced(base()).cuda()
            opt = torch.optim.AdamW(m.parameters(), lr=0.001, fused=True)
            for index in indices(size, seed).cuda():
                b = {**fixed, **{k: v.index_select(0, index) for k, v in data.items()}}
                b["input_ids"] = b["input_ids"].long()
                b["features"] = b["features"].long()
                b["target"] = F.one_hot(b["label"], 4).float()
                loss = m.loss(b, 1, 1)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            torch.save(m.state_dict(), ROOT / f"warm-{size}-{seed}.pt")
            print(size, seed, loss.item(), flush=True)


if __name__ == "__main__":
    main()
