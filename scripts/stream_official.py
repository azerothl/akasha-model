"""Paired GPU evaluation, calibration-only latency selection and cross-fitted field risk."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import SEEDS, components, partitions
from cascade_fit import restore_student
from cascade_official import describe
from delta_fit import contexts, heads, student
from delta_latency import LocalEncoder
from delta_official import residual, route
from episode_audit import tuple_index
from history_fit import DEST, memory, segments
from history_official import batches
from latent_fit import load
from latent_latency import Replay, prepare
from stream_data import ROOT
from stream_fit import KINDS, restore_net
from suffix_fit import restore
from torch.nn import functional as F

from akasha_model.cascade_gate import Gate
from akasha_model.delta_memory import temporal
from akasha_model.history_fusion import pack_trigrams
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence
from akasha_model.risk_bound import certificate
from akasha_model.stream_risk import Hierarchy, TailGate, latency_cutoff

E5 = ("plain", "fusion")


class Experiment:
    directory = ROOT
    anchors = ("decision", "joint")
    base = ("v0", *E5, "decision", "context", *KINDS)
    limited = {"fast": "decision", "limited": "context", "combined": "joint"}
    routed = {"reference": "context", "open": "joint"}
    pairs = (
        ("joint", "replay"),
        ("process", "replay"),
        ("multi", "replay"),
        ("limited", "reference"),
        ("open", "reference"),
        ("combined", "decision"),
        ("reference", "v0"),
    )

    @property
    def arms(self):
        return (*self.base, "adaptive", *self.routed, *self.limited)

    def students(self, seed, tasks=None):
        return {
            "old": None,
            "decision": student(seed, "decision"),
            "context": restore_student(seed, "context"),
            **{k: restore_net(seed, k) for k in KINDS},
        }


GRID = (0.0, 0.1, 0.25, 0.5)


def score(a, task, reader, mem, students, vec, grams, prior):
    if a in students.get("candidates", {}):
        return students["candidates"][a](task, reader["plain"], grams, prior)
    return residual(a, reader, mem, students, vec, grams, prior), None


def calibration_inputs(out):
    # A jointly learned success logit contributes an extra calibration covariate.
    if out.shape[1] not in (11, 12):
        raise ValueError("expected tuple, mass, five marginals and optional success")
    mass = out[:, [5, 11]] if out.shape[1] == 12 else out[:, 5]
    return mass, out[:, 6:11]


def model_fn(a, d, suffix, w, v, m, reader, mem, students, task=None):
    def forward(b):
        success = None
        if a == "v0":
            p = predict(v, b).softmax(-1)
            scores = d.scores(F.pad(p, (0, 5 - p.shape[-1])).reshape(-1, 5, 5))
        elif not getattr(students.get("candidates", {}).get(a), "needs_prior", True):
            scores, success = score(a, task, reader, mem, students, None, b["grams"], None)
        else:
            p, z, c = evidence(m, b)
            prior = suffix(p, z, c, d.scores(p) + w * d.bias)
            scores, success = score(
                a, task, reader, mem, students, b.get("vec"), b.get("grams"), prior
            )
        if "business" in b:
            scores = students["candidates"][a].adjust(task, scores, b["business"])
        prob = scores.softmax(1)
        mass, idx = prob.max(1)
        y = d.options[idx]
        marg = (prob[:, :, None] * (d.options[None] == y[:, None])).sum(1)
        columns = [y.float(), mass[:, None], marg]
        if success is not None:
            columns.append(success.sigmoid()[:, None])
        return torch.cat(columns, 1)

    return forward


def fit(rows, states, ds, readers, mem, students, experiment):
    policy = {}
    x = [describe(r, segments(r), ds) for r in rows]
    gains = {
        k: np.zeros(len(rows)) for k in (*experiment.limited.values(), *experiment.routed.values())
    }
    for t, (ix, v, ids, prior) in states.items():
        labels = torch.tensor(
            [[q["label"] for q in rows[i]["questions"]] for i in ix], device="cuda"
        )
        y = tuple_index(labels, ds[t].options)
        logp = {}
        for a in (*E5, *gains):
            s, _ = score(a, t, readers[t], mem, students, v, ids, prior)
            logp[a] = s.log_softmax(1).gather(1, y[:, None]).flatten()
        valid = torch.tensor([temporal(rows[i]["context"]) for i in ix], device="cuda")
        diff = logp["fusion"] - logp["plain"]
        use = bool(valid.sum() >= 5 and diff[valid].sum() > 0.01 * (valid.sum() + 5))
        policy["adaptive", t] = use
        teacher = logp["plain"] + diff * (valid & use)
        for k in gains:
            gains[k][ix] = (teacher - logp[k]).cpu().numpy()
    return policy, {k: Gate.fit(x, g) for k, g in gains.items()}


def choose(name, row, desc, policy, gates, tails, experiment):
    if name in experiment.base:
        return name
    if name in experiment.limited:
        arm = experiment.limited[name]
        g = gates[arm]
        if not tails[name].choose(float(g.weight @ desc + g.intercept)):
            return arm
    if name in experiment.routed:
        arm = experiment.routed[name]
        if not gates[arm].use_e5(desc):
            return arm
    return route("adaptive", row, policy)


def pack(rows, tensors, ds):
    result = []
    for row, (t, b) in zip(rows, tensors, strict=True):
        assert t == row["workflow"]
        vec, ids = b.pop("vec"), b.pop("grams")
        data = dict(base=b, teacher=dict(b, vec=vec), native=dict(b, grams=ids))
        result.append((row, describe(row, segments(row), ds), data))
    return result


def prepared(a, b):
    return b["base" if a == "v0" else "teacher" if a in E5 else "native"]


class Serve:
    def __init__(self, ds, calls, policy, gates, experiment):
        self.experiment = experiment
        self.ds, self.calls, self.policy, self.gates = ds, calls, policy, gates
        self.encoder = LocalEncoder()
        self.page = torch.empty((1, 3, 384), device="cpu", dtype=torch.long, pin_memory=True)
        self.view = self.page[0].numpy()
        self.ids = torch.empty_like(self.page, device="cuda")
        self.cuts = {}

    def run(self, items, arms, live=False, check=False, fitted=None):
        domains = {t: np.eye(len(self.ds))[i : i + 1] for i, t in enumerate(self.ds)}
        refinement = getattr(self.experiment, "refinement", {})
        preprocessors = getattr(self, "preprocessors", {})
        preparers = getattr(self, "preparers", {})
        times = {a: [] for a in arms}
        outputs = {a: [] for a in arms}
        routes = {a: [] for a in arms}
        for i in range(-32, len(items)):
            if i in (-32, 0):
                tails = {a: TailGate(t) for a, t in self.cuts.items()}
                stream = {a: gate.start() for a, (_, _, gate) in refinement.items()}
            row, x, data = items[i]
            task = row["workflow"]
            offset = i % len(arms)
            for name in arms[offset:] + arms[:offset]:
                # Prepack the filtered native view outside graph timing only.
                alternate = None
                if not live and name in preprocessors:
                    filtered = preprocessors[name](row)
                    if filtered is not row:
                        pack_trigrams(segments(filtered), self.view)
                        alternate = self.ids.copy_(self.page, non_blocking=True)
                start = perf_counter()
                desc = x
                if live and name != "v0" and name not in preparers:
                    current = preprocessors[name](row) if name in preprocessors else row
                    texts = segments(current)
                    if name in self.experiment.limited or name in self.experiment.routed:
                        desc = describe(row, texts, self.ds)
                a = choose(name, row, desc, self.policy, self.gates, tails, self.experiment)
                b = prepared(a, data)
                if alternate is not None:
                    b = dict(b, grams=alternate)
                if name in preparers:
                    # An early selector may need to rebuild both input paths.
                    b = preparers[name](self, name, row, b, live)
                    if isinstance(b, tuple):
                        a, b = b  # A single graph selected before dispatch
                    if not live:
                        start = perf_counter()
                elif live and a != "v0":
                    if a in E5:
                        b = dict(b, vec=self.encoder(texts, 160)[None])
                    else:
                        pack_trigrams(texts, self.view)
                        b = dict(b, grams=self.ids.copy_(self.page, non_blocking=True))
                if name in refinement:
                    a = refinement[name][0]
                fn, graph = self.calls[task, a]
                out = graph(b)
                if name in refinement:
                    _, second, gate = refinement[name]
                    if gate.choose(out.numpy(), domains[task], stream[name]):
                        a = second
                        fn, graph = self.calls[task, a]
                        out = graph(b)
                    # Compare either route using the same observables.
                    out = out[:, :11]
                if fitted is not None:
                    calibrator, threshold, *partial = fitted[name]
                    raw = out.numpy()
                    inputs = (*calibration_inputs(raw), domains[task])
                    _, confidence = calibrator.predict(*inputs)
                    columns = [raw, confidence, confidence >= threshold]
                    if partial:
                        field = partial[0]
                        columns.append(field.emit(raw[:, :5], field.predict(*inputs)))
                    out = torch.from_numpy(np.column_stack(columns))
                dt = 1000 * (perf_counter() - start)
                if i >= 0:
                    if check and name in self.experiment.base:
                        eager = fn(b).cpu()
                        if name in refinement:
                            eager = eager[:, :11]
                        torch.testing.assert_close(eager, out, atol=1e-5, rtol=1e-5)
                    times[name].append(dt)
                    outputs[name].append(out)
                    routes[name].append(a)
        return {k: torch.cat(v).numpy() for k, v in outputs.items()}, times, routes

    def calibrate(self, items):
        _, times, _ = self.run(
            items, ("v0", "adaptive", *self.experiment.limited.values()), live=True
        )
        budget = 2 * np.percentile(times["v0"], 95)
        for name, arm in self.experiment.limited.items():
            gate = self.gates[arm]
            gain = [float(gate.weight @ x + gate.intercept) for _, x, _ in items]
            self.cuts[name] = latency_cutoff(gain, times[arm], times["adaptive"], budget)
        return {
            "budget": float(budget),
            "cuts": self.cuts,
            "p95": {k: float(np.percentile(v, 95)) for k, v in times.items()},
        }


def evaluate(seed, name, sets, times, routes, *, hierarchy=None):
    cal, risk, test = sets
    mass, margin, domain, correct = cal
    if hierarchy is None:
        hierarchy = Hierarchy.fit(mass, margin, domain, correct)
    rp, rc = hierarchy.predict(*risk[:3])
    p, c = hierarchy.predict(*test[:3])
    bad = ~risk[3]
    fields = [
        certificate(rp[:, j], bad[:, j], (0.8, 0.9, 0.95, 0.99), alpha=0.01)[0] for j in range(5)
    ]
    threshold, bounds = certificate(rc, bad.any(1), GRID)
    raw_mass = risk[0] if mass.ndim == 1 else risk[0][:, 0]
    raw = certificate(raw_mass, bad.any(1), GRID)[0]
    test_mass = test[0] if mass.ndim == 1 else test[0][:, 0]
    hits = test[3].all(1)
    if mass.ndim == 2:
        learned = test[0][:, 1]
        keep = learned >= 0.95
        print(
            json.dumps(
                dict(
                    seed=seed,
                    selective=name,
                    predicted_accepts=int(keep.sum()),
                    errors=int((keep & ~hits).sum()),
                    brier=float(np.mean((learned - hits) ** 2)),
                    qualified=certificate(risk[0][:, 1], bad.any(1), GRID)[0],
                )
            ),
            flush=True,
        )
    print(
        json.dumps(
            dict(
                seed=seed,
                arm=name,
                hits=int(hits.sum()),
                fields=int(test[3].sum()),
                e5=sum(k in E5 for k in routes),
                brier=float(np.mean((test_mass - hits) ** 2)),
                calibrated=float(np.mean((c - hits) ** 2)),
                field_raw=float(np.mean((test[1] - test[3]) ** 2)),
                field_cal=float(np.mean((p - test[3]) ** 2)),
                threshold=threshold,
                raw_threshold=raw,
                field_thresholds=fields,
                bounds=bounds,
                ms=np.percentile(times, [50, 95]).tolist(),
            )
        ),
        flush=True,
    )
    return hits.astype(float), dict(
        field=hierarchy.field.tolist(),
        joint=hierarchy.joint.tolist(),
        threshold=threshold,
        fields=fields,
    )


def stress(seed, parts, ds, suffix, w, mem, readers, students, service):
    for split in ("noise", "shift"):
        rows = parts[split]
        predictions = {a: np.zeros((len(rows), 5), dtype=int) for a in service.experiment.base[1:]}
        for t, (ix, v, ids, prior) in contexts(seed, split, parts, ds, suffix, w).items():
            for a in service.experiment.base[1:]:
                s, _ = score(a, t, readers[t], mem, students, v, ids, prior)
                predictions[a][ix] = ds[t].options[s.argmax(1)].cpu().numpy()
        tails = {k: TailGate(t) for k, t in service.cuts.items()}
        y = np.array([[q["label"] for q in r["questions"]] for r in rows])
        desc = [describe(r, segments(r), ds) for r in rows]
        hits = {}
        for arm in service.experiment.arms[1:]:
            p = np.stack(
                [
                    predictions[
                        choose(arm, r, x, service.policy, service.gates, tails, service.experiment)
                    ][i]
                    for i, (r, x) in enumerate(zip(rows, desc, strict=True))
                ]
            )
            hits[arm] = int((p == y).all(1).sum())
        print(json.dumps(dict(seed=seed, split=split, hits=hits, n=len(rows))), flush=True)


def replay(service, items, info, seed):
    params = info["calibration"]
    arms = service.experiment.arms
    fitted = {
        a: (Hierarchy(np.array(p["field"]), np.array(p["joint"])), p["threshold"])
        for a, p in params.items()
    }
    prev, _, dispatch = service.run(items, arms)
    out, cost, routes = service.run(items, arms, live=True, fitted=fitted)
    domain = np.array([[int(t == row["workflow"]) for t in service.ds] for row, _, _ in items])
    accepted = {}
    for a in arms:
        assert routes[a] == dispatch[a]
        np.testing.assert_array_equal(prev[a][:, :5], out[a][:, :5])
        h, t = fitted[a]
        # Appending float64 calibrated confidence promotes the entire output.
        # Replay the raw columns in the dtype used for fitting and live prediction.
        raw = out[a][:, :-2].astype(prev[a].dtype, copy=False)
        _, score = h.predict(*calibration_inputs(raw), domain)
        np.testing.assert_allclose(score, out[a][:, -2], atol=1e-6)
        np.testing.assert_array_equal(score >= t, out[a][:, -1].astype(bool))
        accepted[a] = int(out[a][:, -1].sum())
    print(
        json.dumps(
            dict(
                seed=seed,
                full={a: np.percentile(v, [50, 95]).tolist() for a, v in cost.items()},
                accepted=accepted,
            )
        ),
        flush=True,
    )


@torch.no_grad()
def run(folder, frozen=False, experiment=None):
    experiment = experiment or Experiment()
    parts = partitions(folder)
    ds, packed = prepare(folder)
    items = {
        s: pack(parts[s], batches(parts[s], load(DEST / f"{s}.pt")), ds) for s in ("cal", "risk")
    }
    vec, ids = load(DEST / "test.pt")
    items["test"] = pack(
        parts["test"],
        [(t, dict(b, vec=vec[i : i + 1], grams=ids[i : i + 1])) for i, (t, b) in enumerate(packed)],
        ds,
    )
    records = {k: [] for k in experiment.arms}
    for seed in SEEDS:
        v, m, _, old, _ = components(seed)
        suffix = restore(seed, ds)
        w = old["weight"]
        mem = memory(seed, ds)
        readers = heads(seed, ds)
        students = experiment.students(seed, ds)
        if frozen:
            info = json.loads(
                (experiment.directory / f"policy-{seed}.json").read_text(encoding="utf8")
            )
            assert info["tasks"] == list(ds)
            policy = {("adaptive", t): use for t, use in info["policy"].items()}
            gates = {
                k: Gate(np.array(weight), offset, cutoff)
                for k, (weight, offset, cutoff) in info["gates"].items()
            }
        else:
            policy, gates = fit(
                parts["cal"],
                contexts(seed, "cal", parts, ds, suffix, w),
                ds,
                readers,
                mem,
                students,
                experiment,
            )
        calls = {}
        for t, d in ds.items():
            sample = next(b for row, _, b in items["test"] if row["workflow"] == t)
            for a in experiment.base:
                fn = model_fn(a, d, suffix[t], w, v, m, readers[t], mem, students, t)
                calls[t, a] = fn, Replay(fn, prepared(a, sample))
        service = Serve(ds, calls, policy, gates, experiment)
        if frozen:
            service.cuts = info["latency"]["cuts"]
            stress(seed, parts, ds, suffix, w, mem, readers, students, service)
            replay(service, items["test"], info, seed)
            del service, calls
            continue
        latency = service.calibrate(items["cal"])
        print(json.dumps(dict(seed=seed, latency=latency)), flush=True)
        results = {a: [] for a in experiment.arms}
        for split in ("cal", "risk", "test"):
            outs, times, routes = service.run(items[split], experiment.arms, check=split == "test")
            y = np.array([[q["label"] for q in r["questions"]] for r in parts[split]])
            domain = np.array([[int(t == r["workflow"]) for t in ds] for r in parts[split]])
            for name, out in outs.items():
                if name not in experiment.base:
                    np.testing.assert_array_equal(
                        out, np.stack([outs[a][i] for i, a in enumerate(routes[name])])
                    )
                results[name].append((*calibration_inputs(out), domain, out[:, :5] == y))
        params = {}
        for name in experiment.arms:
            hits, params[name] = evaluate(seed, name, results[name], times[name], routes[name])
            records[name].append(hits)
        # Always measure corrections and regressions on held-out dossiers separately.
        for variant in experiment.anchors:
            teacher = records["plain"][-1].astype(bool)
            baseline = records[variant][-1].astype(bool)
            missed = teacher & ~baseline
            for arm in experiment.base:
                current = records[arm][-1].astype(bool)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            anchor=variant,
                            candidate=arm,
                            available=int(missed.sum()),
                            recovered=int((missed & current).sum()),
                            broken=int((baseline & ~current).sum()),
                            gained=int((~baseline & current).sum()),
                        )
                    )
                )
        info = dict(
            tasks=list(ds),
            policy={t: policy["adaptive", t] for t in ds},
            calibration=params,
            latency=latency,
            gates={k: [g.weight.tolist(), g.intercept, g.cutoff] for k, g in gates.items()},
        )
        (experiment.directory / f"policy-{seed}.json").write_text(json.dumps(info), encoding="utf8")
        live, cost, dispatch = service.run(items["test"], experiment.arms, live=True)
        for a, out in live.items():
            assert dispatch[a] == routes[a]
            np.testing.assert_array_equal(out[:, :5], outs[a][:, :5])
        print(
            json.dumps(
                dict(
                    seed=seed,
                    live={a: np.percentile(v, [50, 95]).tolist() for a, v in cost.items()},
                )
            ),
            flush=True,
        )
        del service, calls
    if frozen:
        return
    paired_intervals(records, experiment.pairs, ds, parts["test"])


def paired_intervals(records, pairs, ds, rows):
    for a, b in pairs:
        diff = (np.array(records[a]) - np.array(records[b])).mean(0)
        rng = np.random.default_rng(128)
        sampled = []
        for t in ds:
            delta = diff[[r["workflow"] == t for r in rows]]
            sampled.append(rng.choice(delta, (10000, len(delta))).sum(1))
        print(
            json.dumps(
                dict(
                    pair=[a, b],
                    ci=np.percentile(sum(sampled) * 100 / len(diff), [2.5, 97.5]).tolist(),
                )
            )
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), frozen="--replay" in sys.argv[2:])
