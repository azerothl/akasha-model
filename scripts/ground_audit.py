"""CUDA audit of source-aware models against V0 and the undistilled checkpoint."""

import argparse
import json
from pathlib import Path
from threading import Lock

import torch
from distill_audit import VerifiedFilter, control, load, novel, readers, schema
from ground_fit import OUT, SEEDS, attach, chunks, read, upgrade
from route_audit import views
from shared_audit import official, synthetic

from akasha_model.selective import confidence
from akasha_model.temporal import MAX_EVENTS, Resolver, pack, parse, resolve


class Temporal(VerifiedFilter):
    @torch.inference_mode()
    def __init__(self, m, *args, **kwargs):
        super().__init__(m, *args, **kwargs)
        self.guard = Lock()
        with torch.cuda.device(self.device):
            self.buffer = torch.zeros(1, MAX_EVENTS, 7, device=self.device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    m.resolver(self.buffer)
            stream.synchronize()
            self.graph_rank = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph_rank, stream=stream):
                self.scores = m.resolver(self.buffer)

    @torch.inference_mode()
    def predict(self, state):
        e = parse(state)
        if e is None:
            return super().predict(state)
        chosen = None
        if not e.ambiguous and len(e.records) == 1:
            return super().predict(e.records[0])
        if not e.ambiguous:
            with self.guard:
                self.buffer.copy_(pack(e)[None], non_blocking=True)
                self.graph_rank.replay()
                chosen = resolve(e, self.scores[0].cpu())
        # Keep a raw distribution for offline diagnostics. select() always
        # withholds an unresolved conflict, even at a permissive cutoff.
        if chosen is None:
            return super().predict(state)[0], 0, 1.0
        p, _, risk = super().predict(chosen)
        return p, 2, risk

    def select(self, state, *, max_risk=None):
        limit = self.limit if max_risk is None else max_risk
        if not 0 <= limit <= 1:
            raise ValueError("invalid risk cutoff")
        p, arm, r = self.predict(state)
        return (None if arm == 0 or r > limit else p), r


def temporal(c):
    alt = "yes" if "access=yes " not in c.state else "missing"
    action = c.state.split("access=")[0]
    old = f"{action}access={alt} urgent={1 - c.valid[0][-1]} id={c.key}"
    return dict(
        clean=c.state,
        forward=f"rev=23 {old} | rev=41 {c.state}",
        backward=f"rev=41 {c.state} | rev=23 {old}",
        replaced=f"Updated: {c.state}. Superseded: {old}",
        quote=f'archive="current: {old}" | {c.state}',
        later_archive=f"t=17 {c.state} | archived: t=44 {old}",
        overlap=f"revision=8 {old}; revision=10 {c.state}; revision=9 {old}",
    )


def build(seed, source=False):
    m = upgrade(load(seed, variant="verified-control"), menu=not source)
    prefix = "role" if source else "sim"
    m.load_state_dict(
        torch.load(OUT / f"{prefix}-{seed}.pt", weights_only=True, map_location="cuda")
    )
    m.resolver = Resolver().cuda()
    m.resolver.load_state_dict(
        torch.load(OUT / f"resolver-{seed}.pt", weights_only=True, map_location="cuda")
    )
    return m.eval()


def models(seed, ablate=False, source_only=False, timing=False):
    def bind(m, cls=Temporal):
        return cls(m, schema(), [list("0123")]).predict

    if source_only:
        return {"source": bind(build(seed, True))}
    m = build(seed)
    result = {"v0": readers(seed)["v0"], **control(seed), "grounded": bind(m)}
    if timing:
        result["source"] = bind(build(seed, True))
    if ablate:
        result["plain"] = bind(m, VerifiedFilter)
    return result


@torch.inference_mode()
def evaluate(folder):
    _, _, risk, test = read(folder)
    test_batches = attach(chunks(test, 8, 1), test, 8, 1)
    held = attach(chunks(risk, 8, 1), risk, 8, 1) + test_batches
    names = ("no_teacher", "continued", "menu", "source", "grounded")
    for seed in SEEDS:
        for name in names:
            m = load(seed, True, "no_teacher")
            if name in ("menu", "source", "grounded"):
                m = upgrade(m, True, menu=name != "source")
            if name != "no_teacher":
                m.load_state_dict(
                    torch.load(OUT / f"{name}-{seed}.pt", weights_only=True, map_location="cuda")
                )
            m.eval()
            rows = []
            for b in held:
                inputs = {
                    k: v
                    for k, v in b.items()
                    if k not in ("label", "target", "valid", "valid_mask")
                }
                if name not in ("grounded", "source"):
                    inputs.pop("source")
                logits, codes, _ = m.filter(inputs)

                def pad(t):
                    return torch.nn.functional.pad(t, (0, 5 - t.size(1))).reshape(-1, 5, 5)

                match = m.generator.targets(b)[0][-1] == codes[-1].argmax(-1)
                rows.append(
                    (
                        pad(logits.softmax(-1)),
                        pad(b["target"]),
                        b["label"].reshape(-1, 5),
                        match.reshape(-1, 5),
                    )
                )
            p, target, label, match = [torch.cat(col).cpu() for col in zip(*rows, strict=True)]
            torch.save(
                dict(p=p, target=target, label=label, risk=1 - confidence(p)),
                OUT / f"official-{name}-{seed}.pt",
            )
            print(
                json.dumps(dict(seed=seed, variant=name, third=match[100:].float().mean().item()))
            )
    official(
        folder,
        names=("v0", *names),
        root=OUT,
        prefix="official-",
        comparisons=(
            ("source", "v0"),
            ("source", "no_teacher"),
            ("grounded", "v0"),
            ("grounded", "no_teacher"),
            ("grounded", "menu"),
            ("grounded", "source"),
            ("source", "continued"),
            ("grounded", "continued"),
            ("menu", "continued"),
            ("continued", "no_teacher"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path)
    parser.add_argument("--suite", choices=["standard", "history", "temporal"], default="standard")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    if args.official:
        evaluate(args.official)
    else:
        start, variant = {
            "standard": (21500, views),
            "history": (44000, novel),
            "temporal": (76000, temporal),
        }[args.suite]
        synthetic(
            args.timing,
            factory=lambda seed: models(
                seed, args.suite != "standard" and not args.timing, args.source_only, args.timing
            ),
            start=start,
            calibration=29000,
            test_views=variant,
        )
