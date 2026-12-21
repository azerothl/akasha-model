"""Request scaling on identical #110 gate fixtures, without checkpoint I/O."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from train_typed_gate_variants import SharedStateScorer, adapter, fixtures

from akasha_model.decision import ByteTokenizer, MaskCollator
from akasha_model.hybrid_bench import Hybrid, links, predict, tiny
from akasha_model.hybrid_shared import LinkedState
from akasha_model.multitask import MultiQuestionCollator, validate_multi


@torch.inference_mode()
def profile(device):
    torch.manual_seed(17)
    case = fixtures("test", 1)[0]
    collate = MaskCollator(ByteTokenizer(), max_len=384, head_max_len=160)
    for mode in ("isolated", "shared", "linked", "shared-linked"):
        model = SharedStateScorer() if mode.startswith("shared") else tiny()
        if mode == "shared-linked":
            model = LinkedState(model)
        if not mode.startswith("shared"):
            model.encoder.max_len = 384
            model.encoder.position = torch.nn.Embedding(384, 32)
        if mode == "linked":
            model = Hybrid(model)
        model.to(device).eval()
        scorer = adapter(model, torch.device(device)) if mode == "shared" else None
        for n in (1, 4, 16):
            qs = [dict(q, id=str(i)) for i, q in enumerate((case["questions"] * 16)[:n])]
            names = [q["id"] for q in qs]
            row = dict(case, questions=qs)
            times = []
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
            for _ in range(35):
                start = perf_counter()
                if mode == "shared-linked":
                    examples = [validate_multi(row)]
                    batch = MultiQuestionCollator(384, 160, 32)(examples)
                    tensors = {
                        k: {i: x.to(device) for i, x in values.items()}
                        for k, values in batch.items()
                    }
                    output = model(tensors, examples, [[names]])
                    for k, x in output.items():
                        (x.sigmoid() if k == "noul" else x.softmax(-1)).cpu()
                elif scorer:
                    scorer.run([row])
                else:
                    b = collate([validate_multi(row)])
                    b["links"] = links([(names, [names])])
                    predict(model, {k: v.to(device) for k, v in b.items()}).softmax(-1).cpu()
                times.append(1000 * (perf_counter() - start))
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        n=n,
                        ms=np.percentile(times[3:], [50, 95]).tolist(),
                        weights=sum(
                            v.numel() * v.element_size() for v in model.state_dict().values()
                        ),
                        peak_extra=torch.cuda.max_memory_allocated() - initial
                        if device == "cuda"
                        else None,
                    )
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    profile(parser.parse_args().device)
