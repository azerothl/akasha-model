"""Joint early routing and error prediction for Tiny typed decisions."""

import torch
from torch import nn
from torch.nn import functional as F

from .hybrid import Hybrid
from .rlcd import grpo_loss
from .robust import ContextResidual, consistency


def valid_winners(b, winners):
    # Synthetic tuples explicitly allow ties. Soft official targets can give
    # positive probability to wrong labels, so use the aligned hard label.
    if "valid" in b:
        return b["target"].gather(1, winners) > 0
    return winners == b["label"][:, None]


class Shared(Hybrid):
    """Three exits with one encoder, one state filter and tied refinement."""

    def __init__(self, base):
        super().__init__(base, "latent", 4)
        width = base.encoder.config.hidden_size
        self.residual = ContextResidual(width, filtered=True)
        self.control = nn.Sequential(
            nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 6)
        )
        self.fast = nn.Linear(width, width)
        self.deep = nn.Linear(width, width)
        self.variant = "shared"

    def encode_context(self, b):
        x = self.encode(b)
        return x, self.filtered_context(b["features"])

    def filtered_context(self, features):
        words = self.residual.words(features)
        context = (
            words
            * torch.sigmoid(self.residual.gate(features) + self.residual.relevance(words))
        ).sum(1)
        return self.residual.context(context)

    def start(self, b, fields, views):
        x, context = self.encode_context(b)
        mask = b["marker_mask"].unsqueeze(-1)
        h = (x * mask).sum(1) / mask.sum(1)
        z = torch.cat((h, context), -1).reshape(-1, fields, views, h.size(1) * 2).mean(1)
        route, risk = self.control(z).chunk(2, -1)
        return x, context, route, risk

    def exit_logits(self, b, x, context, arm):
        if arm == 0:
            return self.base.score_features(x + self.fast(x), b["marker_mask"], b["qtype"])
        return self.concept_logits(b, x, context, arm)[0]

    def concept_logits(self, b, x, context, arm):
        # Attenuate the unfiltered byte stream in the continuous exits.
        opts = 0.15 * x + self.residual.keys(b["keys"])
        x = opts + context[:, None] + self.residual.mix(opts + context[:, None])
        if arm == 1:
            x = self.exchange(x, b)
        else:
            x = x + self.deep(x)
            for _ in range(4):
                x = x + 0.25 * (self.exchange(x, b) - x + self.transition(x))
        bias, codes = self.generator(x, b)
        scale = 1 if self.training else self.base.temperature[b["qtype"]][:, None]
        return (
            self.base.score_features(x, b["marker_mask"], b["qtype"])
            + 0.2 * bias.masked_fill(~b["marker_mask"], 0) / scale
        ), codes

    def outputs(self, b, fields=5, views=1):
        x, context, route, risk = self.start(b, fields, views)
        scores = torch.stack([self.exit_logits(b, x, context, i) for i in range(3)], 1)
        return scores, route, risk

    def forward(self, b, fields=5, views=1):
        scores, route, risk = self.outputs(b, fields, views)
        arm = route.argmax(-1)
        idx = arm[:, None].expand(-1, fields, -1).reshape(-1)
        return (
            scores[torch.arange(len(idx), device=idx.device), idx],
            arm,
            risk.gather(-1, arm[..., None]).squeeze(-1).sigmoid(),
        )

    def trace(self, *args, **kwargs):
        raise ValueError("use outputs for shared decisions")

    def loss(self, b, fields=5, views=2):
        scores, route, risk = self.outputs(b, fields, views)
        losses = []
        for s in scores.unbind(1):
            if views == 2:
                losses.append(grpo_loss(s, b, 0.1, 0.1, 0.1)["total"] + 0.5 * consistency(s, b))
            else:
                losses.append(F.cross_entropy(s, b["target"]))
        with torch.no_grad():
            valid = valid_winners(b, scores.argmax(-1))
            valid = valid.reshape(-1, fields, views, 3)
            errors = (~valid.all(1)).float()
            cost = errors + 0.5 * (~valid).float().mean(1) + scores.new_tensor([0.0, 0.025, 0.065])
            teacher = (-cost / 0.12).softmax(-1)
        routing = -(teacher * route.log_softmax(-1)).sum(-1).mean()
        risk_loss = F.binary_cross_entropy_with_logits(risk, errors)
        return torch.stack(losses).mean() + 0.3 * routing + 0.25 * risk_loss


class PreparedShared:
    """Schema-first Tiny serving. Capture the trunk and each exit independently."""

    @torch.inference_mode()
    def __init__(self, model, questions, groups=(), *, graph=False, canonical_choice=True):
        from .continuous import PreparedSchema
        from .hybrid import links
        from .hybrid_codes import DIM, semantic_key
        from .robust import features

        if not isinstance(model, Shared) or model.training:
            raise ValueError("expected evaluation Shared model")
        self.model = model
        self.schema = PreparedSchema(model.base, questions, canonical_choice=canonical_choice)
        self.device = self.schema.device
        self.fields = len(questions)
        keys = torch.zeros(*self.schema.b["marker_mask"].shape, DIM)
        for i, (q, options) in enumerate(zip(questions, self.schema.options, strict=True)):
            for j, name in enumerate(options):
                keys[i, j] = semantic_key(q["type"], name)
        self.ids = features("").to(self.device)
        self.batch = dict(
            self.schema.b,
            keys=keys.to(self.device),
            features=self.ids.expand(self.fields, -1),
            links=links([(self.schema.names, groups)]).to(self.device),
            input_ids=self.schema.ids,
        )
        self.graph = graph
        if graph:
            if self.device.type != "cuda":
                raise ValueError("CUDA required for replay")
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._start()
                        for i in range(3):
                            self._finish(i)
                stream.synchronize()
                self.trunk = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.trunk, stream=stream):
                    self.meta = self._start()
                self.exits = []
                for i in range(3):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        p = self._finish(i)
                    self.exits.append((g, p))

    def _start(self):
        self.batch["attention_mask"] = self.schema.ids.ne(0)
        self.x, self.context, route, risk = self.model.start(self.batch, self.fields, 1)
        return torch.cat((route.flatten(), risk.sigmoid().flatten()))

    def _finish(self, i):
        logits = self.model.exit_logits(self.batch, self.x, self.context, i)
        logits = torch.nan_to_num(logits, nan=torch.nan, posinf=torch.nan, neginf=torch.nan)
        return torch.zeros_like(logits).scatter(1, self.batch["option_order"], logits.softmax(-1))

    @torch.inference_mode()
    def predict(self, state, *, max_risk=1.0, minimize_risk=False):
        """Return (probabilities or None, exit, estimated whole-request error)."""
        import math

        from .robust import features

        if not 0 <= max_risk <= 1:
            raise ValueError("invalid risk cutoff")
        with self.schema.lock:
            self.schema.ids.copy_(self.schema.pack(state), non_blocking=True)
            self.ids.copy_(features(state, bind=True), non_blocking=True)
            if self.graph:
                self.trunk.replay()
                meta = self.meta
            else:
                meta = self._start()
            values = meta.tolist()
            if not all(map(math.isfinite, values)):
                raise FloatingPointError("invalid routing scores")
            arm = (
                min(range(3), key=values[3:].__getitem__)
                if minimize_risk
                else max(range(3), key=values.__getitem__)
            )
            risk = values[3 + arm]
            if risk > max_risk:
                return None, arm, risk
            if self.graph:
                g, p = self.exits[arm]
                g.replay()
            else:
                p = self._finish(arm)
            result = p.cpu()
            if not torch.isfinite(result).all():
                raise FloatingPointError("nonfinite decision")
            return result, arm, risk


def load_shared(path, device="cpu"):
    """Restore a Tiny 160 shared state dict, separate from historical checkpoints."""
    from .hybrid import tiny

    model = Shared(tiny())
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    model.base.set_temperature(model.base.temperature.clone())
    return model.to(device).eval()
