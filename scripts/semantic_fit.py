"""Train the shared adapter on the existing official split and case trajectories."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import components, decoders, partitions
from episode_audit import tuple_index
from episode_data import SEEDS, Weights, attach, chunks, inputs, load, train
from plan_cases import simulate
from plan_world import OUT as WORLD
from semantic_data import OUT, datasets, variants
from torch.nn import functional as F

from akasha_model.case_world import PLANS, returns
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence
from akasha_model.semantic_world import SharedWorld, paired_loss, replan


def batches(rows):
    return [inputs(b) for b in attach(chunks(rows, 16, 1), rows, 16, 1)]


def flags(rows):
    return torch.tensor([[q["label"] for q in r["questions"][1:4]] for r in rows], device="cuda")


@torch.no_grad()
def cache(m, bs):
    return tuple(torch.cat(t) for t in zip(*(evidence(m, b) for b in bs), strict=True))


@torch.no_grad()
def report(seed, arm, model, phrases, contexts, actions, z, observed):
    for i, language in enumerate(("base", "syn", "fr", "es")):
        h = model.state(phrases[i], contexts[i])
        pred = (
            model.predict(h.repeat_interleave(16, 0), actions.repeat(len(z), 1))
            .sigmoid()
            .reshape_as(z)
        )
        scores = returns(pred)
        raw = scores.argmax(1)
        safe = replan(scores, observed)
        assert not z[torch.arange(len(z), device=z.device), safe, 1, 4].any()
        print(
            json.dumps(
                dict(
                    seed=seed,
                    arm=arm,
                    view=language,
                    raw=simulate(z, raw // 4, raw),
                    safe=simulate(z, safe // 4, safe),
                    state=float(((pred > 0.5) == z).all(-1).float().mean()),
                    changed=int((raw != safe).sum()),
                )
            ),
            flush=True,
        )


def main(folder, compact=False):
    if compact:
        from compact_fit import encode, student, training_data

        from akasha_model.compact_world import SplitWorld

        teacher = training_data()
        (OUT.parent / "compact").mkdir(exist_ok=True)
    official = partitions(folder)["train"]
    ds = decoders(official)
    tasks = list(ds)
    obs = {k: [r for r in official if r["workflow"] == k] for k in tasks}
    records = []
    train_rows, y, test, z = datasets(records)
    host = torch.tensor(records, device="cuda")
    phrases, held = load(OUT / "phrases.pt")
    actions = torch.tensor(PLANS, device="cuda")
    labels = returns(y).argmax(1) // 4
    states = flags(train_rows)
    rows = [variants(train_rows, i) for i in range(4)]
    tests = [variants(test, i) for i in (0, 4, 5, 6)]
    vb = chunks([r for group in zip(*rows, strict=True) for r in group], 48, 1)
    bs = [batches(r) for r in rows + tests]
    if compact:
        phrases = torch.stack([encode(r) for r in rows])
        held = torch.stack([encode(r) for r in tests])
    official_batches = {k: batches(obs[k]) for k in tasks}
    for seed in SEEDS:
        v, m, _, old, _ = components(seed)
        v.set_temperature(torch.ones(3))
        torch.manual_seed(seed)
        train(v.train(), vb.copy(), seed, 240, Weights(coherence=0))
        v.eval()
        with torch.no_grad():
            for i, language in enumerate(("base", "syn", "fr", "es")):
                direct = torch.cat([predict(v, b)[::5] for b in bs[i + 4]]).argmax(1)
                print(
                    json.dumps(
                        dict(seed=seed, arm="v0_aug", view=language, raw=simulate(z, direct, None))
                    ),
                    flush=True,
                )
            ctx = [cache(m, b)[2] for b in bs]
            contexts, t = torch.stack(ctx[:4]), torch.stack(ctx[4:])
            source = {}
            for k, d in ds.items():
                p, code, c = cache(m, official_batches[k])
                targets = torch.tensor(
                    [[q["label"] for q in r["questions"]] for r in obs[k]], device="cuda"
                )
                source[k] = (
                    code,
                    c,
                    d.scores(p) + old["weight"] * d.bias,
                    tuple_index(targets, d.options),
                )
        for arm in ("split",) if compact else ("official", "joint", "contrast"):
            torch.manual_seed(seed)
            if compact:
                model = SplitWorld(tasks).cuda()
                initial = load(OUT / f"contrast-{seed}.pt")
                assert set(initial) == set(SharedWorld(tasks).state_dict())
                model.load_state_dict(initial, strict=False)
                model.encoder.load_state_dict(student(*teacher))
                model.isolate()
            else:
                model = SharedWorld(tasks).cuda()
                model.case.load_state_dict(load(WORLD / f"case-{seed}.pt"))
            opt = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
            for step in range(240):
                task = tasks[step % len(tasks)]
                code, c, prior, target = source[task]
                j = torch.randint(len(c), (48,), device="cuda")
                scores = model.score(task, code[j], c[j], prior[j], ds[task].options)
                loss = F.cross_entropy(scores, target[j])
                i = torch.randint(len(y), (48,), device="cuda")
                a = torch.randint(16, (48,), device="cuda")
                lang = torch.randint(4, (48,), device="cuda")
                if arm != "official":
                    h = model.state(phrases[lang, i], contexts[lang, i])
                    loss = loss + F.binary_cross_entropy_with_logits(
                        model.predict(h, actions[a]), y[i, a]
                    )
                    loss = (
                        loss
                        + 0.25 * F.cross_entropy(model.case.policy(h), labels[i])
                        + 0.5
                        * F.binary_cross_entropy_with_logits(model.flags(h), states[i].float())
                    )
                    if compact:
                        loss = loss + F.cross_entropy(model.propose(h), returns(y[i]).argmax(1))
                    if arm in ("contrast", "split"):
                        other = (lang + 1 + step % 3) % 4
                        pair = model.state(phrases[other, i], contexts[other, i])
                        loss = loss + 0.2 * paired_loss(h, pair, states[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            dest = OUT.parent / "compact" if compact else OUT
            torch.save(model.state_dict(), dest / f"{arm}-{seed}.pt")
            if arm != "official":
                report(seed, arm, model, held, t, actions, z, host)
            print(json.dumps(dict(seed=seed, trained=arm)), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--compact" in sys.argv)
