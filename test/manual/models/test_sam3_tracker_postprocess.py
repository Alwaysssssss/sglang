import numpy as np
import pytest
import torch
from sglang.multimodal_gen.runtime.sam3.upstream import perflib
from sglang.multimodal_gen.runtime.sam3.upstream.model.sam3_video_inference import (
    Sam3VideoInferenceWithInstanceInteractivity,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA mask")
@pytest.mark.parametrize("scenario", ["visible", "single_pixel", "empty", "suppressed"])
def test_tracker_output_matches_full_postprocessing(monkeypatch, scenario):
    monkeypatch.setattr(perflib, "is_enabled", True)
    # Singleton outputs require no tracker model or weights.
    model = Sam3VideoInferenceWithInstanceInteractivity.__new__(
        Sam3VideoInferenceWithInstanceInteractivity
    )
    model.world_size = 1
    height, width = 541, 959
    state = {"orig_height": height, "orig_width": width}
    mask = torch.zeros(1, height, width, device="cuda", dtype=torch.bool)
    if scenario in {"visible", "suppressed"}:
        mask[:, 17:43, 21:155] = True
    elif scenario == "single_pixel":
        mask[:, -1, -1] = True
    out = {
        "obj_id_to_mask": {37: mask},
        "obj_id_to_score": {37: 0.7},
        "obj_id_to_tracker_score": {37: 0.9},
        "frame_stats": {"num_obj_tracked": 1},
    }
    hidden = {37} if scenario == "suppressed" else set()
    expected = model._postprocess_output(state, out, suppressed_obj_ids=hidden)
    actual = model._postprocess_tracker_output(state, out, suppressed_obj_ids=hidden)
    assert actual.keys() == expected.keys()
    assert actual["frame_stats"] == expected["frame_stats"]
    for key in ("out_obj_ids", "out_probs", "out_boxes_xywh", "out_binary_masks"):
        assert actual[key].dtype == expected[key].dtype
        np.testing.assert_array_equal(actual[key], expected[key])
