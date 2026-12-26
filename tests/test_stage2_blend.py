"""python tests/test_stage2_blend.py"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.ensemble_super import STAGE2_MODEL_SETS, load_model_instance  # noqa: E402
from src.stage2b_staircase import Stage2bStaircaseEngine, blend_probs  # noqa: E402

assert math.isclose(blend_probs([0.5, 0.5, 0.5]), 0.5)
assert math.isclose(blend_probs([0.9, 0.1, 0.5]), 0.5)  # opposite scores cancel
assert blend_probs([0.9, 0.9, 0.2]) > 0.5 > blend_probs([0.1, 0.1, 0.8])
assert 0.0 < blend_probs([0.0, 0.0, 0.0]) < blend_probs([1.0, 1.0, 1.0]) < 1.0  # saturated tiers stay finite

assert STAGE2_MODEL_SETS["relabel_v1"] == ("pc3d_tier3_relabel_v1", "pc3d_dt3_relabel_v1", "stgcn_relabel_v1")
assert STAGE2_MODEL_SETS["gd2_v1"] == ("pc3d_tier3_gd2_v1", "pc3d_dt3_gd2_v1", "stgcn_gd2_v1")
assert STAGE2_MODEL_SETS["gd2_v2"] == ("pc3d_tier3_gd2_v2", "pc3d_dt3_gd2_v2", "stgcn_gd2_v2")
assert STAGE2_MODEL_SETS["gd2_story_v1"] == ("pc3d_tier3_gd2_story_v1", "pc3d_dt3_gd2_story_v1", "stgcn_gd2_story_v1")
assert STAGE2_MODEL_SETS["gd2_story_v2"] == ("pc3d_tier3_gd2_story_v2", "pc3d_dt3_gd2_story_v2", "stgcn_gd2_story_v2")
for k in STAGE2_MODEL_SETS["relabel_v1"]:
    meta = load_model_instance(k, torch.device("cpu"))
    assert meta["score_mode"] == "logit", f"{k} expected score_mode='logit', got {meta['score_mode']}"

eng = Stage2bStaircaseEngine(backend="pytorch", device=torch.device("cpu"))
assert eng.blend and eng.tier1_key == "pc3d_tier3_gd2_story_v2"
dummy_clip = torch.zeros(50, 17, 2)
eng.reset_temporal_state()
r_clip1 = eng.evaluate_clip(dummy_clip)
r_clip2 = eng.evaluate_clip(dummy_clip)
assert r_clip1["resolved_tier"] == 3 and 0.0 <= r_clip1["confidence"] <= 1.0
assert r_clip2["resolved_tier"] == 3 and 0.0 <= r_clip2["confidence"] <= 1.0
r_vid = eng.evaluate_video(dummy_clip.unsqueeze(0).permute(0, 3, 1, 2).unsqueeze(-1))
assert r_vid["resolved_tier"] == 3 and 0.0 <= r_vid["confidence"] <= 1.0

# Guard: story_cbn must reject blend=False rather than silently falling back to uncalibrated RMD
try:
    t1, t2, t3 = STAGE2_MODEL_SETS["gd2_story_v2"]
    eng_bad = Stage2bStaircaseEngine(t1, t2, t3, backend="pytorch", device=torch.device("cpu"), blend=False)
    eng_bad.evaluate_clip(dummy_clip)
    raise AssertionError("Expected ValueError for story_cbn with blend=False")
except ValueError:
    pass

for tag, check_file in (("gd2_v2", "stgcn_gd2_v2.pth"), ("gd2_story_v1", "stgcn_gd2_story_v1.pth")):
    if os.path.exists(os.path.join(os.path.dirname(__file__), "..", "weights", check_file)):
        t1, t2, t3 = STAGE2_MODEL_SETS[tag]
        e_alt = Stage2bStaircaseEngine(t1, t2, t3, backend="pytorch", device=torch.device("cpu"), blend=True)
        r_alt = e_alt.evaluate_clip(dummy_clip)
        assert r_alt["resolved_tier"] == 3 and 0.0 <= r_alt["confidence"] <= 1.0
print("ok")
