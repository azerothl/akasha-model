"""Local screenshot decisions for the example interface profile."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch import nn

from ._scoring import Prediction
from .inference import _answers
from .model import select_device
from .offline import resolve_local_checkpoint
from .primitives import ChoiceQuestion, DecisionRequest, NoulQuestion

SECTIONS = ("overview", "activity", "settings")
SIZE = (96, 64)
MAX_PIXELS = 4_194_304
MAX_FILE_BYTES = 16 * 1024 * 1024
FORMAT = "akasha-capture-interface-v1"


def image_tensor(image: Image.Image) -> torch.Tensor:
    pixels = np.array(image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))
    return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)


def read_capture(path: str | Path) -> torch.Tensor:
    candidate = Path(path).expanduser()
    try:
        with candidate.open("rb") as handle:
            handle.seek(0, 2)
            if handle.tell() > MAX_FILE_BYTES:
                raise ValueError("image exceeds 16 MiB")
            handle.seek(0)
            with Image.open(handle, formats=("PNG", "JPEG")) as image:
                if image.width < 32 or image.height < 24 or image.width * image.height > MAX_PIXELS:
                    raise ValueError("image resolution must be at least 32x24 and at most 4,194,304 pixels")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("image must be a static capture")
                return image_tensor(image)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("could not read a local PNG or JPEG capture") from exc


class CaptureModel(nn.Module):
    """Small image encoder with heads for the two documented screenshot tasks."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 12)), nn.Flatten(),
            nn.Linear(24 * 8 * 12, 48), nn.ReLU(),
        )
        self.sections = nn.Linear(48, len(SECTIONS))
        self.dialog = nn.Linear(48, 2)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        contrast = image - image.mean(dim=(-2, -1), keepdim=True)
        contrast = contrast / contrast.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(.05)
        state = self.encoder(contrast)
        return self.sections(state), self.dialog(state)


class CaptureScorer:
    """Score only the two tasks defined by the trained local capture profile."""

    def __init__(self, checkpoint: str | Path, *, device: str = "cpu") -> None:
        path = resolve_local_checkpoint(checkpoint)
        payload = torch.load(path, weights_only=True, map_location="cpu")
        if (not isinstance(payload, dict) or payload.get("kind") != FORMAT
                or not isinstance(payload.get("state_dict"), dict)):
            raise ValueError("checkpoint is not a compatible capture profile")
        self.device = select_device(device)
        self.model = CaptureModel()
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(
        self, image: str | Path, questions: Sequence[ChoiceQuestion | NoulQuestion],
    ) -> dict[str, dict]:
        request = DecisionRequest("local capture", tuple(questions))
        for question in request.questions:
            if isinstance(question, ChoiceQuestion) and question.question_id == "active_section":
                if any(option.name not in SECTIONS for option in question.options):
                    raise ValueError("unsupported section for this capture profile")
            elif not isinstance(question, NoulQuestion) or question.question_id != "confirmation_dialog":
                raise ValueError("capture profile supports active_section Choice and confirmation_dialog Noul")
        section, dialog = self.model(read_capture(image).unsqueeze(0).to(self.device))
        values, winners = {}, {}
        for question in request.questions:
            logits = dialog[0]
            if isinstance(question, ChoiceQuestion):
                logits = section[0, [SECTIONS.index(option.name) for option in question.options]]
            qid = question.question_id
            values[qid] = logits.softmax(-1).cpu().tolist()
            winners[qid] = max(range(len(values[qid])), key=values[qid].__getitem__)
        return _answers(request, Prediction(values, winners), None)
