"""Opt-in local typed inference. Historical DecisionScorer is unchanged."""

from dataclasses import dataclass

import torch

from ._scoring import Prediction
from .decision import ByteTokenizer, MaskCollator, collate_items
from .hybrid import links, load_hybrid, tiny
from .hybrid_adaptive import adaptive
from .hybrid_codes import DIM, semantic_key
from .inference import _answers, _encode_request
from .model import select_device
from .robust import features
from .selective import abstain, agreement


@dataclass(frozen=True)
class Result:
    answers: dict
    passes: int
    abstained: bool


class HybridScorer:
    """Load a versioned Tiny experiment. Configure links per request."""

    def __init__(self, path, device="cpu", allow_evidence=None):
        self.device = select_device(device)
        self.model = load_hybrid(path, tiny()).to(self.device)
        self.collator = MaskCollator(ByteTokenizer(), max_len=160, head_max_len=96)
        self.allow_evidence = allow_evidence

    @torch.inference_mode()
    def predict(
        self,
        request,
        groups=(),
        *,
        policy=None,
        temperatures=None,
        post=None,
        conflicts=None,
        threshold=None,
    ):
        row = _encode_request(request)
        names = [q["id"] for q in row["questions"]]
        neighbours = links([(names, groups)])
        rows = []
        options = []
        for q in row["questions"]:
            kind = q["type"]
            values = (
                [v["name"] for v in q["options"]]
                if kind == "choice"
                else q.get("levels", ["false", "true"])
            )
            order = (
                sorted(range(len(values)), key=values.__getitem__)
                if kind == "choice"
                else list(range(len(values)))
            )
            rows.append(self.collator.encode_question(row["context"], q, order))
            options.append([values[i] for i in order])
        b = collate_items(rows, 0)
        b["links"] = neighbours
        width = b["marker_mask"].size(1)
        if hasattr(self.model, "routes"):
            b["paths"] = torch.stack(
                [
                    self.model.routes.membership(v if q["type"] == "choice" else [], width)
                    for q, v in zip(row["questions"], options, strict=True)
                ]
            )
        if hasattr(self.model, "generator"):
            keys = torch.zeros(len(names), width, DIM)
            for i, (q, values) in enumerate(zip(row["questions"], options, strict=True)):
                for j, v in enumerate(values):
                    keys[i, j] = semantic_key(q["type"], v)
            b["keys"] = keys
            if self.model.variant in ("robust", "filtered", "bound", "latent"):
                b["features"] = features(
                    row["context"], bind=self.model.variant in ("bound", "latent")
                ).expand(len(names), -1)
        for k in ("target", "label"):
            del b[k]
        b = {k: v.to(self.device) for k, v in b.items()}
        if policy is None:
            logits = self.model(b)
            passes = self.model.depth + int(hasattr(self.model, "generator"))
        else:
            if conflicts is None or temperatures is None or post is None:
                raise ValueError("supply a calibrated policy and conflict detector")
            t = torch.as_tensor(temperatures, device=self.device)
            scale = torch.as_tensor(post, device=self.device)
            if (
                t.shape != (policy.limit, 3)
                or scale.shape != (3,)
                or not all(torch.isfinite(x).all() and (x > 0).all() for x in (t, scale))
            ):
                raise ValueError("invalid calibration")
            logits, count, stop = adaptive(self.model, b, len(names), policy, t, conflicts)
            passes = int(count[0])
            if stop[0]:
                return Result({}, passes, True)
            logits = logits / scale[b["qtype"]][:, None]
        p = torch.zeros_like(logits).scatter(1, b["option_order"], logits.softmax(-1)).cpu()
        if abstain(p, threshold):
            return Result({}, passes, True)
        prediction = Prediction(
            {n: p[i, : len(options[i])].tolist() for i, n in enumerate(names)},
            dict(zip(names, p.argmax(-1).tolist(), strict=True)),
        )
        return Result(_answers(request, prediction, self.allow_evidence), passes, False)

    def prepare(self, request, groups=(), *, graph=False):
        """Prepare continuous schema once. Rebuild if questions or weights change."""
        if self.model.variant not in ("continuous", "robust", "filtered", "bound", "latent"):
            raise ValueError("prepared scoring requires a continuous checkpoint")
        return PreparedDecisions(self, request, groups, graph)

    def predict_many(self, requests, **kwargs):
        return [self.predict(request, **kwargs) for request in requests]


class PreparedDecisions:
    """Fixed typed questions, fresh state and evidence on every prediction."""

    def __init__(self, scorer, request, groups, graph):
        from .continuous import PreparedSchema

        self.questions = request.questions
        self.rules = request.evidence_rules
        self.allow_evidence = scorer.allow_evidence
        self.runner = PreparedSchema(
            scorer.model, _encode_request(request)["questions"], groups, graph=graph
        )

    def predict(self, state, *, threshold=None, verifier=None):
        from .primitives import DecisionRequest

        request = DecisionRequest(state, self.questions, self.rules)
        p = self.runner.probabilities(state)
        passes = self.runner.model.depth + 1
        if verifier is not None:
            if self.questions != verifier.questions or verifier.runner.model is self.runner.model:
                raise ValueError("use a distinct verifier with identical questions")
            passes += verifier.runner.model.depth + 1
            second = verifier.runner.probabilities(state)
            if not agreement(p, second, 0.0 if threshold is None else threshold):
                return Result({}, passes, True)
        elif abstain(p, threshold):
            return Result({}, passes, True)
        names = self.runner.names
        prediction = Prediction(
            {n: p[i, : len(self.runner.options[i])].tolist() for i, n in enumerate(names)},
            dict(zip(names, p.argmax(-1).tolist(), strict=True)),
        )
        return Result(_answers(request, prediction, self.allow_evidence), passes, False)
