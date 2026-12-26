"""Compare head-only and joint tuning with matched dossier and process batches."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from branch_official import Branch
from delta_fit import contexts, heads
from flow_fit import Candidate as Parent
from flow_fit import lessons
from foresight_roll import domains, frozen
from history_fit import memory
from jointcast_fit import grams, trajectory
from jointcast_views import augmented
from latent_fit import load
from relay_fit import training
from suffix_fit import restore
from torch.nn import functional as F

from akasha_model.coadapt import CoAdapt, field_loss
from akasha_model.flow import memory_loss
from akasha_model.jointcast import forecast_loss, temporal_loss
from akasha_model.scaleup import schedule

ROOT = Path("runs/coadapt")
KINDS = tuple(
    f"{base}_{mode}" for base in ("large", "small") for mode in ("head", "joint", "expert")
)
FOCUS = {"customer_service", "invoice_processing"}


def initialize(kind, parent, reference, tasks):
    base, mode = kind.split("_")
    large = base == "large"
    model = CoAdapt(tasks, large, mode == "expert").cuda()
    if large:
        model.net.encoder.load_state_dict(reference.base.encoder.state_dict())
        model.net.head.load_state_dict(reference.base.head.state_dict())
        model.specialist.load_state_dict(reference.specialist.state_dict())
    else:
        model.net.load_state_dict(parent.model.net.state_dict())
    model.net.first.load_state_dict(parent.model.net.first.state_dict())
    model.tail.load_state_dict(parent.model.tail.state_dict())
    model.transition.load_state_dict(parent.model.transition.state_dict())
    return model


def optimizer(model, mode):
    groups = []

    def add(module, lr, update=True):
        module.requires_grad_(update)
        if update:
            groups.append(dict(params=module.parameters(), lr=lr))

    add(model.net.head, 0.00016)
    if model.large:
        add(model.specialist, 0.00012)
    add(model.net.encoder, 0.000035 if model.large else 0.00008, mode != "head")
    for module in (model.net.first, model.tail, model.transition):
        add(module, 0.00015, mode != "head")
    if model.adapters is not None:
        add(model.adapters, 0.00045)
    return torch.optim.AdamW(groups, weight_decay=0.02, fused=True)


@torch.no_grad()
def training_data(parent, reference, train, inputs, readers, large):
    data = []
    for t, (name, ids, y, options, _, teacher) in enumerate(train):
        read = readers[name]["plain"]
        prior = inputs[name][3] if large else parent.bias[name]
        if large:
            x = reference.base.encoder(ids)
            f = parent.model(x)
            h = read(torch.cat((x.mean(1), x[:, 2] - x[:, 0]), 1), prior)
            h = reference.base.head(t, x, f, h, options, False)[0]
            original = reference.specialist(t, x, f, h, options)[0]
        else:
            original = parent.model.decide(t, ids, options, prior)
        data.append((name, ids, y, options, read, prior, original, teacher[0]))
    return data


def fit(
    seed,
    kind,
    parent,
    reference,
    data,
    windows,
    views,
    first,
    mem,
    lesson,
    *,
    model=None,
    directory=ROOT,
    check_start=True,
):
    torch.manual_seed(seed)
    mode = kind.split("_")[1]
    if model is None:
        model = initialize(kind, parent, reference, len(data))
    opt = optimizer(model, mode)
    model.eval()
    if check_start:
        with torch.no_grad():
            for t, (_, ids, _, options, read, prior, original, _) in enumerate(data):
                torch.testing.assert_close(
                    model.decide(t, ids, options, prior, read), original, atol=2e-5, rtol=1e-4
                )
    model.train()
    words, meaning, examples = lesson
    torch.manual_seed(seed)
    for step, (domain, idx) in enumerate(schedule([len(w[1]) for w in windows], seed)):
        keys, x, y, z, table, codes = windows[domain]
        idx = idx.cuda()
        prefix, labels = x[idx], y[idx]
        forecast, conditional = model.train_forecast(model.net.encoder(keys[prefix]), z, labels)
        goal = trajectory(first, table[prefix], z, codes)
        process = (
            0.25 * forecast_loss(forecast, z, labels)
            + 0.12 * temporal_loss(forecast, goal, labels >= 0)
            + 0.15 * conditional
        )
        encoded = model.net.encoder(words)
        pairs, *rest = [v[step] for v in examples]
        recall = memory_loss(mem, model.net.head, encoded[pairs], *rest)
        t = step % len(data)
        name, ids, target, options, read, prior, original, teacher = data[t]
        i = torch.randint(len(ids), (48,), device="cuda")
        batch = ids[i]
        if not model.large:
            batch = torch.cat((batch[:32], views[name][(step // len(data)) % 2, i[32:]]))
        scores = model.decide(t, batch, options, prior[i] if model.large else prior, read)
        # Match both the original prediction and corrected teacher. No held-out targets.
        soft = 0.5 * ((teacher[i] / 2).softmax(1) + (original[i] / 2).softmax(1))
        decision = 0.4 * F.cross_entropy(scores, target[i]) + 4 * F.kl_div(
            (scores / 2).log_softmax(1), soft, reduction="batchmean"
        )
        if mode == "expert":
            decision = decision + (0.5 if name in FOCUS else 0.15) * field_loss(
                scores, options, target[i]
            )
        loss = process + decision + 0.12 * recall + 0.1 * (1 - (encoded * meaning).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        if step == 0 and mode != "head":
            for module in (model.net.encoder, model.net.first, model.transition, model.net.head):
                assert any(
                    p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
                )
        opt.step()
    assert torch.isfinite(loss)
    print(
        seed,
        kind,
        step + 1,
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        float(loss.detach()),
        flush=True,
    )
    torch.save(
        dict(tasks=[d[0] for d in data], kind=kind, model=model.state_dict(), bias=parent.bias),
        directory / f"{kind}-{seed}.pt",
    )


def main(folder):
    parts = partitions(folder)
    rows = parts["train"]
    ds = decoders(rows)
    aug = augmented(rows)
    data = list(domains())
    assert sum(len(w[1]) for w in data) == 343940
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        inputs = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        views = {k: aug[:, v[0]] for k, v in inputs.items()}
        reference = Branch().students(seed, ds)["candidates"]["fix"]
        readers = heads(seed, ds)
        train = training(rows, inputs, ds, readers, reference)
        encoder = reference.base.encoder
        first = frozen(seed, "scale").first
        windows = [
            (keys, x, y, z, encoder(keys), encoder(grams(targets)))
            for keys, x, y, z, targets in data
        ]
        mem = memory(seed, ds)
        lesson = lessons(seed, reference, mem, len(schedule([len(w[1]) for w in data], seed)))
        for base, key in (("large", "t_mem"), ("small", "j_mem")):
            parent = Parent(seed, key, ds)
            batches = training_data(parent, reference, train, inputs, readers, base == "large")
            for kind in KINDS:
                if kind.startswith(base) and not (
                    "--resume" in sys.argv and (ROOT / f"{kind}-{seed}.pt").exists()
                ):
                    fit(seed, kind, parent, reference, batches, windows, views, first, mem, lesson)


class Candidate:
    def __init__(self, seed, kind, ds):
        state = load(ROOT / f"{kind}-{seed}.pt")
        assert kind in KINDS and state["kind"] == kind and list(ds) == state["tasks"]
        self.needs_prior = kind.startswith("large")
        self.model = CoAdapt(len(ds), self.needs_prior, kind.endswith("expert")).cuda()
        self.model.load_state_dict(state["model"])
        self.model.eval().requires_grad_(False)
        self.index = {k: i for i, k in enumerate(ds)}
        self.bias = state["bias"]

    def __call__(self, name, read, ids, prior):
        bias = prior if self.needs_prior else self.bias[name]
        return self.model.decide(self.index[name], ids, read.options, bias, read), None


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    main(Path(sys.argv[1]))
