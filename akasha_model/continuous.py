"""Prepared schema for repeated Tiny MASK inference, including continuous residuals."""

from threading import Lock

import numpy as np
import torch

from .decision import ByteTokenizer, MaskCollator, TinyEncoder, collate_items, decision_logits
from .hybrid import Hybrid, links
from .hybrid_codes import DIM, semantic_key
from .robust import features
from .sequence import serialize_state


class PreparedSchema:
    """Bind immutable weights and questions. Only the state changes between calls."""

    @torch.inference_mode()
    def __init__(self, model, questions, groups=(), *, canonical_choice=True, graph=False):
        self.model = model
        self.hybrid = isinstance(model, Hybrid)
        base = model.base if self.hybrid else model
        if (
            model.training
            or not isinstance(base.encoder, TinyEncoder)
            or base.encoder.max_len != 160
        ):
            raise ValueError("requires evaluation Tiny MASK with length 160")
        if self.hybrid and model.variant not in (
            "continuous",
            "robust",
            "filtered",
            "bound",
            "latent",
        ):
            raise ValueError("only continuous hybrids support prepared inference")
        self.device = next(model.parameters()).device
        if graph and self.device.type != "cuda":
            raise ValueError("CUDA graph requires CUDA")
        self.lock = Lock()
        names = [q["id"] for q in questions]
        neighbours = links([(names, groups)])
        collator = MaskCollator(ByteTokenizer(), max_len=160, head_max_len=96)
        items = []
        self.names = names
        self.options = []
        for q in questions:
            kind = q["type"]
            if kind == "choice":
                values = [v["name"] if isinstance(v, dict) else v for v in q["options"]]
            else:
                values = q.get("levels", ["false", "true"])
            order = list(range(len(values)))
            if canonical_choice and kind == "choice":
                order.sort(key=values.__getitem__)
            self.options.append([values[i] for i in order])
            item = collator.encode_question("", dict(q, label=0, target=None), order)
            items.append(item)
        self.prefix = np.zeros((len(items), 160), dtype=np.int64)
        self.offsets = []
        for row, item in enumerate(items):
            prefix = item["ids"][:-1]
            self.prefix[row, : len(prefix)] = prefix
            self.offsets.append(len(prefix))
        b = collate_items(items, 0)
        fixed = {
            k: b[k] for k in ("marker_mask", "marker_pos", "option_ends", "qtype", "option_order")
        }
        if self.hybrid:
            fixed["links"] = neighbours
            keys = torch.zeros(*b["marker_mask"].shape, DIM)
            for i, (q, options) in enumerate(zip(questions, self.options, strict=True)):
                for j, name in enumerate(options):
                    keys[i, j] = semantic_key(q["type"], name)
            fixed["keys"] = keys
        self.b = {k: v.to(self.device) for k, v in fixed.items()}
        self.feature_ids = None
        if self.hybrid and model.variant in ("robust", "filtered", "bound", "latent"):
            self.feature_ids = features("").to(self.device)
            self.b["features"] = self.feature_ids.expand(len(names), -1)
        self.ids = self.pack("").to(self.device)
        self.graph = None
        if graph:
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._forward()
                stream.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self._forward()

    def pack(self, state):
        raw = serialize_state(state).replace("[MASK]", " ").encode("utf-8", errors="replace")
        tokens = np.frombuffer(raw[:160], dtype=np.uint8).astype(np.int64) + 5
        ids = self.prefix.copy()
        for row, start in enumerate(self.offsets):
            end = min(start + len(tokens), 159)
            ids[row, start:end] = tokens[: end - start]
            ids[row, end] = ByteTokenizer.sep_token_id
        return torch.from_numpy(ids)

    def _forward(self):
        b = dict(self.b, input_ids=self.ids, attention_mask=self.ids.ne(0))
        if self.hybrid:
            logits = self.model._trace_unchecked(b, final_only=True)[-1]
        else:
            logits = decision_logits(self.model, b)
        # A single -inf would silently become a zero probability. Propagate
        # invalid logits through the graph and reject on the existing CPU read.
        logits = torch.nan_to_num(logits, nan=torch.nan, posinf=torch.nan, neginf=torch.nan)
        return torch.zeros_like(logits).scatter(1, b["option_order"], logits.softmax(-1))

    @torch.inference_mode()
    def probabilities(self, state):
        ids = self.pack(state)
        with self.lock:
            if self.feature_ids is not None:
                self.feature_ids.copy_(
                    features(state, bind=self.model.variant in ("bound", "latent")),
                    non_blocking=True,
                )
            self.ids.copy_(ids, non_blocking=True)
            if self.graph is None:
                out = self._forward()
            else:
                self.graph.replay()
                out = self.output
            result = out.cpu()
            if not torch.isfinite(result).all():
                raise FloatingPointError("nonfinite decision")
            return result
