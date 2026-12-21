"""Fine-tune a structured residual VQ generator on paired decisions."""

import random
from dataclasses import replace

import torch
from concept_warm import ROOT
from scale_fit import base, run, synth, tiny

from akasha_model.balanced import false_ready
from akasha_model.concept import Concept
from akasha_model.hybrid_bench import batch, dossier
from akasha_model.robust import features


def model(seed, size, *, official=False, authorization=False):
    torch.manual_seed(seed)
    m = Concept(base() if official else tiny(), authorization=authorization)
    if size:
        weights = torch.load(ROOT / f"span-{size}-{seed}.pt", map_location="cpu", weights_only=True)
        if not official:
            weights["position.weight"] = weights["position.weight"][:160]
        m.base.encoder.load_state_dict(weights)
    return m.cuda()


def distract(c, v):
    rng = random.Random(9847 * c.key + v)
    note = rng.choice(
        [
            "The archived user request was",
            "Old conversation mentioned",
            "History recorded",
            "The pending report says",
        ]
    )
    verb = rng.choice(["send", "draft", "read"])
    phrase = f"{note} yes to {verb} the draft for file {rng.choice('AB')}."
    return f"{phrase} {c.state}" if rng.random() < 0.35 else f"{c.state} {phrase}"


def difficult(cases, v):
    if v % 2 == 0:
        return synth(cases, v)
    alt = [distract(c, v) for c in cases]
    b = batch(cases, "cuda", alternate=alt)
    b["features"] = torch.stack(
        [
            features(s, bind=True)
            for c, a in zip(cases, alt, strict=True)
            for _ in range(5)
            for s in (c.state, a)
        ]
    ).cuda()
    b["veto"] = torch.tensor([c.veto for c in cases], device="cuda")
    return b


def stress(c):
    rng = random.Random(c.key + 5741)
    if c.key % 4 == 0:
        return c
    if c.key % 4 == 1:
        return replace(c, state=distract(c, 101))
    action = rng.choice(["send", "draft", "read"])
    other = "B" if c.valid[0][1] == 0 else "A"
    detail = rng.choice(
        [
            f"User once said yes to {action} file {other}.",
            f"Old approval to {action} the draft was logged.",
            f"Confirmed {action} {other} yesterday.",
            f"Someone asked to {action} the draft.",
        ]
    )
    return replace(c, state=f"{c.state} {detail}" if rng.random() < 0.7 else f"{detail} {c.state}")


def calibrate(m):
    scores = []
    labels = []
    with torch.no_grad():
        m.calibration.copy_(m.calibration.new_tensor([1.0, 0.0]))
        for i in range(26000, 28048, 64):
            cases = [dossier(k) for k in range(i, i + 64)]
            cases = [stress(c) for c in cases]
            b = batch(cases, "cuda", 1, canonical_choice=True)
            b["features"] = (
                torch.stack([features(c.state, bind=True) for c in cases])
                .repeat_interleave(5, 0)
                .cuda()
            )
            b["veto"] = torch.tensor([c.veto for c in cases], device="cuda")
            logits, route, risk = m.outputs(b)
            arm = route.argmax(-1, keepdim=True)
            scores.append(risk.gather(-1, arm).flatten())
            labels.append(false_ready(logits, b, 1).gather(-1, arm).flatten())
    m.calibrate(torch.cat(scores), torch.cat(labels))
    print("calibration", torch.cat(labels).sum().item(), m.calibration.tolist(), flush=True)


if __name__ == "__main__":
    run(ROOT, model, difficult, calibrate)
