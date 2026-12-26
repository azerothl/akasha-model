# ruff: noqa: E402 -- skip torch imports on Path A
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from akasha_model.hybrid_vision import RoutedController
from akasha_model.vision import DoomScorerV2


def test_joint_checkpoint_and_action_remap():
    payload = torch.load(
        Path(__file__).parents[1] / "examples/checkpoints/joint-imitation.pt",
        map_location="cpu",
        weights_only=True,
    )
    direct = DoomScorerV2(actions=12, width=payload["width"], rank=payload["rank"]).eval()
    routed = RoutedController(actions=12, width=payload["width"], rank=payload["rank"]).eval()
    for model in (direct, routed):
        model.load_state_dict(payload["model"])
    frames = torch.randn(2, 4, 120, 160)
    for ids in (torch.arange(7), torch.arange(7, 12)):
        a, _, ta = direct.forward_trace(frames, ids)
        b, _, tb = routed.forward_trace(frames, ids)
        torch.testing.assert_close(ta["attention_map"], tb["attention_map"])
        assert not torch.allclose(a.softmax(-1), b.softmax(-1))
        torch.testing.assert_close(b, routed(frames, ids.flip(0))[0].flip(-1))
        torch.testing.assert_close(tb["probabilities"], b.softmax(-1))
