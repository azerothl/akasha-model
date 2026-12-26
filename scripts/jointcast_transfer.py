"""Direct three-pair accuracy, frozen process transfer and planning probes."""

import sys
from pathlib import Path

from adaptive_official import decoders, partitions
from jointcast_fit import KINDS, ROOT, Candidate
from relay_transfer import audit
from relay_transfer import main as transfer
from repair_fit import restore
from repair_memory import main as memory
from scaleup_fit import trained

from akasha_model.jointcast import supported_path


def models(seed, ds):
    source = restore(seed, "continued", ds)[0].net
    yield "continued", source.encoder, source.first
    for kind in KINDS:
        model = Candidate(seed, kind, ds).model
        yield kind, model.net.encoder, model if model.tail is not None else model.net.first


def encoders(seed, tasks):
    yield "scale", trained(seed, "scale")
    for name, encoder, _ in models(seed, sorted(tasks)):
        yield name, encoder


if __name__ == "__main__":
    if "--memory" in sys.argv:
        memory(extended=True, model_factory=encoders)
    elif "--support" in sys.argv:
        ds = decoders(partitions(Path(sys.argv[1]))["train"])
        audit(ds, models, decoder=supported_path)
    else:
        transfer(Path(sys.argv[1]), models, ROOT)
