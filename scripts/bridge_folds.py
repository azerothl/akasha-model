"""Train both complete deployable native stacks from scratch in each context fold."""

import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, partitions
from branch_native import fold_data
from bridge_data import ROOT
from foresight_roll import domains
from history_fit import DEST
from latent_fit import load
from torch import nn
from torch.nn import functional as F

from akasha_model.align import align_predictor
from akasha_model.coadapt import CoAdapt, field_loss
from akasha_model.dispatch import facts
from akasha_model.history_fusion import Fusion
from akasha_model.jointcast import forecast_loss
from akasha_model.refeed import folds
from akasha_model.scaleup import schedule


class Native(nn.Module):
    """Prior, numerical evidence, reader, encoder and future predictor belong to this fold."""

    def __init__(self, ds, widths, large):
        super().__init__()
        self.model = CoAdapt(len(ds), large, False)
        self.index = {t: i for i, t in enumerate(ds)}
        self.reader = nn.ModuleList(Fusion(d.options, 768) for d in ds.values()) if large else None
        self.local = nn.ModuleList(nn.Linear(widths[k], 25) for k in ds)
        self.bias = nn.ParameterList(
            nn.Parameter(0.5 * d.bias.detach(), requires_grad=False) for d in ds.values()
        )

    def forward(self, name, ids, options, meta, h):
        return self.alternatives(name, ids, options, meta, (h,))[0]

    def alternatives(self, name, ids, options, meta, horizons):
        t = self.index[name]
        prior = self.bias[t]
        reader = self.reader[t] if self.reader is not None else None
        scores = self.model.decide_many(t, ids, options, prior, reader, horizons=horizons)
        evidence = self.local[t](meta).reshape(-1, 5, 5)
        local = evidence[:, torch.arange(5, device=ids.device), options].sum(2)
        return tuple(s + local for s in scores)


@torch.no_grad()
def align(nets, windows, ids):
    old = deepcopy(nets[0].model)
    for target, source in ((nets[0].model, nets[1].model), (nets[1].model, old)):

        def pairs(target=target, source=source):
            for keys, x, *_ in windows:
                prefix = keys[x[:1536]]
                yield target.net.encoder(prefix), source.net.encoder(prefix)
            yield target.net.encoder(ids), source.net.encoder(ids)

        align_predictor(target, source, pairs())


def train(rows, seed, train_idx, windows, vec, ids, meta):
    ds, data = fold_data(rows, train_idx)
    torch.manual_seed(seed)
    nets = [Native(ds, {t: meta[t].shape[1] for t in ds}, large).cuda() for large in (False, True)]
    batches = schedule([len(w[1]) for w in windows], seed)
    for step, (domain, idx) in enumerate(batches):
        if step == len(batches) // 2:
            align(nets, windows, ids[train_idx])
        if step in (0, len(batches) // 2):
            opt = torch.optim.AdamW(
                [p for net in nets for p in net.parameters() if p.requires_grad],
                lr=0.002 if step == 0 else 0.00085,
                weight_decay=0.02,
                fused=True,
            )
        keys, x, y, bank, _ = windows[domain]
        idx = idx.cuda()
        prefix, labels = keys[x[idx]], y[idx]
        task = list(ds)[step % len(ds)]
        ix, target = data[task]
        batch = torch.randint(len(ix), (64,), device="cuda")
        take = ix[batch]
        options = ds[task].options
        opt.zero_grad()
        # A balanced exposure to every prefix length in every workflow.
        depth = (step // len(ds) + step % len(ds)) % 4
        losses = []
        for net in nets:
            model = net.model
            trajectory, conditional = model.train_forecast(model.net.encoder(prefix), bank, labels)
            process = forecast_loss(trajectory, bank, labels) + 0.5 * conditional
            logits = net(task, ids[take], options, meta[task][take], depth)
            decision = F.cross_entropy(logits, target[batch]) + 0.6 * field_loss(
                logits, options, target[batch]
            )
            meaning = 1 - (model.net.encoder(ids[take]) * vec[take]).sum(-1).mean()
            losses.append(decision + 0.23 * process + 0.35 * meaning)
        loss = sum(losses)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    return [net.eval() for net in nets], ds


def main(folder):
    rows = partitions(folder)["train"]
    vec, ids = load(DEST / "train.pt")
    windows = list(domains())
    assert len(rows) == len(ids) == len(vec) == 1000 and sum(len(w[1]) for w in windows) == 343940
    meta = {}
    for task in sorted({r["workflow"] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r["workflow"] == task]
        value = torch.tensor([facts(rows[i]) for i in ix], device="cuda", dtype=torch.float32)
        meta[task] = value.new_zeros(len(rows), value.shape[1])
        meta[task][ix] = value
    for seed in SEEDS:
        split = folds(rows, seed)
        for f in (*range(5), -1):
            path = ROOT / f"native-{seed}-{f}.pt"
            if "--resume" in sys.argv and path.exists():
                continue
            start = time.monotonic()
            train_idx = np.flatnonzero(split != f)
            nets, ds = train(rows, seed, train_idx, windows, vec, ids, meta)
            state = dict(
                tasks=list(ds),
                train=torch.tensor(train_idx),
                widths={k: v.shape[1] for k, v in meta.items()},
            )
            if f == -1:
                state["models"] = [net.state_dict() for net in nets]
            else:
                state["scores"] = {}
                with torch.no_grad():
                    for task, d in ds.items():
                        ix = [i for i in np.flatnonzero(split == f) if rows[i]["workflow"] == task]
                        outputs = torch.stack(
                            [
                                net(task, ids[ix], d.options, meta[task][ix], h)
                                for net in nets
                                for h in range(4)
                            ],
                            1,
                        )
                        assert torch.isfinite(outputs).all()
                        state["scores"][task] = (torch.tensor(ix), outputs.cpu())
            torch.save(state, path)
            print(seed, f, len(train_idx), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
