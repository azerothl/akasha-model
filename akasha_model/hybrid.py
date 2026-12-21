"""Experimental linked MASK decisions. Link scopes are explicit and request-local."""

import torch
from torch import nn

from .decision import DecisionModel, TinyEncoder
from .hybrid_codes import Generator
from .hybrid_routes import Routes


def tiny():
    return DecisionModel(
        TinyEncoder(hidden_size=32, layers=1, max_len=160, dropout=0.0),
        head_layers=0,
        option_pooling="marker_span_mean",
    )


def links(requests, views=1):
    """Build padded neighbourhoods in request/question/permutation order."""
    rows = []
    if views < 1:
        raise ValueError("invalid view count")
    for names, groups in requests:
        if (
            not names
            or any(not isinstance(n, str) or not n.strip() for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("invalid question ids")
        offset = len(rows)
        positions = {n: offset + i * views for i, n in enumerate(names)}
        members = {}
        for group in groups:
            if not group:
                raise ValueError("empty group")
            for n in group:
                if n not in positions or n in members:
                    raise ValueError("unknown or duplicate group member")
                members[n] = group
        for n in names:
            for v in range(views):
                rows.append([positions[j] + v for j in members.get(n, [n])])
    width = max(map(len, rows))
    return torch.tensor([r + [-1] * (width - len(r)) for r in rows])


class Hybrid(nn.Module):
    def __init__(self, base, variant="v1", depth=1, paths=None):
        super().__init__()
        if depth not in (1, 2, 4) or (depth != 1 and variant not in ("v2", "untied", "latent")):
            raise ValueError("unsupported refinement budget")
        if variant not in (
            "v1",
            "v2",
            "untied",
            "v3",
            "v4",
            "continuous",
            "robust",
            "filtered",
            "bound",
            "latent",
        ):
            raise ValueError("unknown variant")
        self.depth = depth
        self.base = base
        self.variant = variant
        width = base.encoder.config.hidden_size
        self.mix = nn.MultiheadAttention(width, 1, batch_first=True)

        if variant == "v3":
            self.routes = Routes(width, paths or {})
        if variant in ("v4", "continuous", "robust", "filtered", "bound", "latent"):
            self.generator = Generator(
                width, variant in ("continuous", "robust", "filtered", "bound", "latent")
            )
        if variant in ("robust", "filtered", "bound", "latent"):
            from .robust import ContextResidual

            base.encoder.local_options = True
            self.residual = ContextResidual(width, filtered=variant in ("filtered", "bound"))
        if variant == "latent":
            self.transition = nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
            )
        self.extra = nn.ModuleList(
            nn.MultiheadAttention(width, 1, batch_first=True)
            for _ in range(depth - 1)
            if variant == "untied"
        )

    def set_temperature(self, t):
        self.base.set_temperature(t)

    def encode(self, b):
        mask = b["attention_mask"]
        if self.variant in ("filtered", "bound"):
            # Schema-first Tiny only. Route state through the learned filter.
            mask = mask.bool() & (b["input_ids"].eq(2).long().cumsum(1) < 2)
        return self.base.option_features(
            b["input_ids"],
            mask,
            b["marker_pos"],
            b["marker_mask"],
            b["qtype"],
            b["option_ends"],
        )

    def exchange(self, x, b, step=0):
        ids = b["links"]
        if ids.size(1) == 1:
            return x
        mask = b["marker_mask"].unsqueeze(-1)
        pool = (x * mask).sum(1) / mask.sum(1)
        neighbours = pool[ids.clamp_min(0)]
        block = self.extra[step - 1] if self.extra and step else self.mix
        message = block(x, neighbours, neighbours, key_padding_mask=ids < 0, need_weights=False)[0]
        return x + message * (ids.ge(0).sum(1) > 1)[:, None, None]

    def _trace_unchecked(self, b, aux=None, *, final_only=False):
        x = self.encode(b)
        if self.variant in ("robust", "filtered", "bound", "latent"):
            x = self.residual(x, b)
        outputs = []
        for step in range(self.depth):
            if self.variant == "latent":
                mixed = self.exchange(x, b, step)
                x = x + 0.25 * (mixed - x + self.transition(mixed))
            else:
                x = self.exchange(x, b, step)
            if not final_only or step + 1 == self.depth:
                outputs.append(self.base.score_features(x, b["marker_mask"], b["qtype"]))
        # Calibrate the complete decision, including residual route/code logits.
        scale = 1.0 if self.training else self.base.temperature[b["qtype"]][:, None]
        if self.variant == "v3":
            bias, levels = self.routes(x, b)
            outputs[-1] = outputs[-1] + bias / scale
            if aux is not None:
                aux["levels"] = levels
        if hasattr(self, "generator"):
            bias, codes = self.generator(x, b)
            outputs[-1] = outputs[-1] + 0.2 * bias.masked_fill(~b["marker_mask"], 0) / scale
            if aux is not None:
                aux["codes"] = codes
        return outputs

    def trace(self, b, aux=None):
        outputs = self._trace_unchecked(b, aux)
        if not torch.isfinite(torch.stack(outputs)).all():
            raise FloatingPointError("nonfinite decision")
        return outputs

    def forward(self, b):
        return self.trace(b)[-1]


def unstable(outputs):
    """Flag A-B-A winner cycles without treating steady answers as oscillations."""
    winners = torch.stack(outputs).argmax(-1)
    return ((winners[2:] == winners[:-2]) & (winners[1:-1] != winners[2:])).any(0)


def save_hybrid(model, path):
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            version=1,
            code_mode=model.variant if hasattr(model, "generator") else None,
            variant=model.variant,
            depth=model.depth,
            pooling=model.base.option_pooling,
            paths=model.routes.paths if hasattr(model, "routes") else None,
            state=model.state_dict(),
        ),
        path,
    )


def load_hybrid(path, base):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("version") != 1 or record.get("pooling") != base.option_pooling:
        raise ValueError("incompatible hybrid checkpoint")
    model = Hybrid(base, record["variant"], record["depth"], record["paths"])
    if hasattr(model, "generator") and record.get("code_mode") != model.variant:
        raise ValueError("incompatible generator and tokenizer")
    model.load_state_dict(record["state"], strict=True)
    model.base.set_temperature(model.base.temperature.clone())
    if hasattr(model, "generator"):
        model.generator.tokenizer.requires_grad_(False)
    return model.eval()
