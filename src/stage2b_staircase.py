"""
src/stage2b_staircase.py

Component 4: Stage 2b Biomechanical Action Recognition & Anomaly Gating Engine (TensorRT Accelerated).
Default baseline (`gd2_story_v2`): 3-model output-blend with GD2 Story-Structured Triplet distillation + 25-concept Temporal Story-CBN + causal EMA:
  Tier 1: PoseConv3D Tier 3 (`pc3d_tier3_gd2_story_v2`, 598k params, 3D CNN)
  Tier 2: PoseConv3D Distilled T3 (`pc3d_dt3_gd2_story_v2`, 598k params, Relational KD, Zero-Copy Heatmap Reuse)
  Tier 3: ST-GCN (`stgcn_gd2_story_v2`, 3.01M params, 2D Graph CNN)

Legacy staircase cascade (`live`, `sim`) and `sim3` sets remain supported via `tier*_key` / `blend=False`.
All backbones run natively via NVIDIA TensorRT engines compiled from universal .onnx blueprints.
Strict GPU enforcement (No CPU fallback).
"""

import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
try:
    import tensorrt as trt
except ImportError:
    trt = None

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from src.skeleton_utils import normalize_skeleton_clip
from models.ensemble_super import load_model_instance, compute_relative_mahalanobis_distance
from src.engine_builder import ensure_engine, get_hardware_precision
from src.trt_runner import TRTCudaGraphRunner


def blend_probs(probs) -> float:
    """Probability whose logit is the mean of the given probabilities' logits."""
    z = [math.log(p / (1.0 - p)) for p in (min(max(p, 1e-6), 1.0 - 1e-6) for p in probs)]
    return 1.0 / (1.0 + math.exp(-sum(z) / len(z)))


def rasterize_heatmap_from_coords(
    clip: Union[np.ndarray, torch.Tensor],
    clip_length: int = 50,
    H: int = 56,
    W: int = 56,
    sigma: float = 1.5,
    device: Optional[torch.device] = None,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Fast vectorized GPU rasterizer converting skeleton coordinates (T, 17, 2)
    into a 3D spatiotemporal heatmap volume tensor of shape (1, 17, 50, 56, 56).

    normalize=True  : input is raw pixel keypoints; torso-normalize here (as PoseConv3DHeatmapDataset does).
    normalize=False : input is already torso-normalized (Stage 2a output). Normalizing it a second time
                      trips the 10 px guards in normalize_skeleton_clip, falls back to scale=100 and
                      collapses the whole skeleton onto the centre cell.
    """
    if device is None:
        device = clip.device if isinstance(clip, torch.Tensor) else (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

    if not isinstance(clip, torch.Tensor):
        clip = torch.from_numpy(clip).float().to(device)
    else:
        clip = clip.float().to(device)

    # Ensure shape (T, 17, 2)
    if clip.dim() == 5:  # (1, 2, T, V, 1)
        clip = clip[0, :2, :, :, 0].permute(1, 2, 0)
    elif clip.dim() == 4 and clip.shape[0] in (2, 3):  # (2|3, T, V, M)
        clip = clip[:2, :, :, 0].permute(1, 2, 0)
    elif clip.dim() == 4 and clip.shape[1] == 2:  # (1, 2, T, V, M)
        clip = clip[0, :2, :, :, 0].permute(1, 2, 0)
    elif clip.dim() == 4 and clip.shape[-1] == 2:  # (1, T, 17, 2)
        clip = clip.squeeze(0)

    current_len = clip.shape[0]
    if current_len < clip_length:
        pad = torch.zeros((clip_length - current_len, clip.shape[1], clip.shape[2]), dtype=torch.float32, device=device)
        clip = torch.cat([clip, pad], dim=0)
    elif current_len > clip_length:
        clip = clip[:clip_length]

    # Torso-scale normalization (exactly once)
    normed_kpts = normalize_skeleton_clip(clip) if normalize else clip  # (50, 17, 2)

    # Canonical mapping [-3.0, 3.0] -> [0.0, 1.0]
    mapped_x = torch.clamp((normed_kpts[..., 0] + 3.0) / 6.0, 0.0, 1.0)
    mapped_y = torch.clamp((normed_kpts[..., 1] + 3.0) / 6.0, 0.0, 1.0)

    valid = torch.sum(torch.abs(clip), dim=-1) > 1e-4  # (50, 17)

    kx = mapped_x.permute(1, 0).unsqueeze(-1).unsqueeze(-1)  # (17, 50, 1, 1)
    ky = mapped_y.permute(1, 0).unsqueeze(-1).unsqueeze(-1)
    vm = valid.float().permute(1, 0).unsqueeze(-1).unsqueeze(-1)

    y_grid = torch.linspace(0.0, 1.0, H, device=device).view(1, 1, H, 1)
    x_grid = torch.linspace(0.0, 1.0, W, device=device).view(1, 1, 1, W)

    s2 = 2.0 * ((sigma / float(W)) ** 2)
    dist_sq = (x_grid - kx) ** 2 + (y_grid - ky) ** 2
    heatmap = torch.exp(-dist_sq / s2) * vm  # (17, 50, 56, 56)

    return heatmap.unsqueeze(0)  # (1, 17, 50, 56, 56)


class TensorRTActionModel:
    """
    Ultra-low latency, zero-copy TensorRT inference engine for Action models.
    Uses TRTCudaGraphRunner (static buffers + CUDA Graph capture) to remove per-layer
    launch overhead while preserving exact numerical parity.
    """
    def __init__(
        self,
        engine_path: str,
        input_name: str,
        device: str = "cuda:0",
        onnx_path: Optional[str] = None,
        use_cuda_graph: bool = True,
    ):
        self.device = torch.device(device)
        self.input_name = input_name
        try:
            self.runner = TRTCudaGraphRunner(
                engine_path,
                device=device,
                use_cuda_graph=use_cuda_graph,
                input_name=input_name,
            )
        except Exception:
            if onnx_path and os.path.exists(onnx_path):
                print(f"[STAGE 2b WARNING] Incompatible or corrupted engine detected: {os.path.basename(engine_path)}")
                print(f"                   Recompiling from ONNX blueprint {os.path.basename(onnx_path)}...")
                if os.path.exists(engine_path):
                    os.remove(engine_path)
                ensure_engine(onnx_path, engine_path, workspace_gb=1.0)
                self.runner = TRTCudaGraphRunner(
                    engine_path,
                    device=device,
                    use_cuda_graph=use_cuda_graph,
                    input_name=input_name,
                )
            else:
                raise
        self.engine = self.runner.engine
        self.context = self.runner.context
        self.stream = self.runner.stream

    def __call__(self, x: torch.Tensor, return_features: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        if not x.is_cuda:
            x = x.to(self.device)
        B = x.shape[0]
        if B == 1:
            out = self.runner.run_tensor(x)
            if return_features:
                return out["logits"], out["feats"]
            return out["logits"]

        logits_list = []
        feats_list = []
        for b in range(B):
            out = self.runner.run_tensor(x[b:b+1])
            logits_list.append(out["logits"])
            feats_list.append(out["feats"])

        all_logits = torch.cat(logits_list, dim=0)
        all_feats = torch.cat(feats_list, dim=0)
        if return_features:
            return all_logits, all_feats
        return all_logits


class Stage2bStaircaseEngine:
    """
    Production Champion 2 Staircase Cascade Action Engine (TensorRT Accelerated).
    Executes sequential single-model tier escalation with zero-copy GPU heatmap reuse.
    """

    def __init__(
        self,
        tier1_key: str = "pc3d_tier3_gd2_story_v2",
        tier2_key: str = "pc3d_dt3_gd2_story_v2",
        tier3_key: str = "stgcn_gd2_story_v2",
        p_low1: float = -1.0,
        p_high1: float = 2.0,
        p_low2: float = -1.0,
        p_high2: float = 2.0,
        tau3: float = 0.5,
        device: Optional[torch.device] = None,
        backend: str = "tensorrt",
        blend: bool = True,
    ):
        self.backend = backend.lower()
        self.blend = blend  # the verdict uses the mean of all three tier scores; set p bounds so no tier exits early
        if self.backend == "tensorrt":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "[STAGE 2b CRITICAL ERROR] TensorRT Stage 2b Action Engine strictly requires an NVIDIA CUDA GPU.\n"
                    "CPU execution is not supported by TensorRT."
                )
            self.device = device or torch.device("cuda:0")
        else:
            if torch.cuda.is_available():
                self.device = device or torch.device("cuda:0")
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                self.device = device or torch.device("xpu:0")
            else:
                self.device = device or torch.device("cpu")

        self.tier1_key = tier1_key
        self.tier2_key = tier2_key
        self.tier3_key = tier3_key

        self.p_low1 = float(p_low1)
        self.p_high1 = float(p_high1)
        self.p_low2 = float(p_low2)
        self.p_high2 = float(p_high2)
        self.tau3 = float(tau3)

        if self.backend == "pytorch":
            print(f"[STAGE 2b] Initializing Staircase Cascade Engine (Champion 2 PyTorch Eager) on {self.device}...")
            print(f"           Tier 1: {self.tier1_key}  (Exit bounds: [{self.p_low1:.2f}, {self.p_high1:.2f}])")
            print(f"           Tier 2: {self.tier2_key}  (Exit bounds: [{self.p_low2:.2f}, {self.p_high2:.2f}])")
            print(f"           Tier 3: {self.tier3_key}  (Verdict tau={self.tau3:.2f})")
            self.models = {}
            for key in [self.tier1_key, self.tier2_key, self.tier3_key]:
                meta = load_model_instance(key, self.device)
                meta["rmd_mu_all"] = torch.cat([meta["mu_0"].reshape(1, -1), meta["mu_c"]], dim=0).float().contiguous()
                meta["rmd_inv_all"] = torch.cat([meta["inv_Sigma_0"].unsqueeze(0), meta["inv_Sigma_c"]], dim=0).float().contiguous()
                if meta.get("gd2_w") is not None:
                    meta["gd2_w"] = meta["gd2_w"].to(self.device).float().contiguous()
                self.models[key] = meta
            print("           -> All 3 Cascade Tiers Loaded & Locked in PyTorch Eager.")
        else:
            prec, _ = get_hardware_precision()
            print(f"[STAGE 2b] Initializing Staircase Cascade Engine (Champion 2 TensorRT {prec}) on {self.device}...")
            print(f"           Tier 1: {self.tier1_key}  (Exit bounds: [{self.p_low1:.2f}, {self.p_high1:.2f}])")
            print(f"           Tier 2: {self.tier2_key}  (Exit bounds: [{self.p_low2:.2f}, {self.p_high2:.2f}])")
            print(f"           Tier 3: {self.tier3_key}  (Verdict tau={self.tau3:.2f})")

            weights_dir = os.path.join(REPO_DIR, "weights")

            # Map model keys to onnx and engine paths
            engine_configs = {
                "pc3d_tier3": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_downscale_tier3.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_downscale_tier3.engine"),
                    "input_name": "heatmap",
                },
                "pc3d_dt3": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_distill_dt3.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_distill_dt3.engine"),
                    "input_name": "heatmap",
                },
                "stgcn": {
                    "onnx": os.path.join(weights_dir, "stgcn.onnx"),
                    "engine": os.path.join(weights_dir, "stgcn.engine"),
                    "input_name": "coords",
                },
                "pc3d_tier3_sim": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_tier3_sim_v2.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_tier3_sim_v2.engine"),
                    "input_name": "heatmap",
                },
                "pc3d_dt3_sim": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_dt3_sim_v2.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_dt3_sim_v2.engine"),
                    "input_name": "heatmap",
                },
                "stgcn_sim": {
                    "onnx": os.path.join(weights_dir, "stgcn_sim_v2.onnx"),
                    "engine": os.path.join(weights_dir, "stgcn_sim_v2.engine"),
                    "input_name": "coords",
                },
                **{f"stgcn_sim3_{m}": {
                    "onnx": os.path.join(weights_dir, f"stgcn_sim3_{m}.onnx"),
                    "engine": os.path.join(weights_dir, f"stgcn_sim3_{m}.engine"),
                    "input_name": "coords",
                } for m in ("old", "fixed", "mix")},
                "pc3d_tier3_relabel_v1": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_tier3_relabel_v1.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_tier3_relabel_v1.engine"),
                    "input_name": "heatmap",
                },
                "pc3d_dt3_relabel_v1": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_dt3_relabel_v1.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_dt3_relabel_v1.engine"),
                    "input_name": "heatmap",
                },
                "stgcn_relabel_v1": {
                    "onnx": os.path.join(weights_dir, "stgcn_relabel_v1.onnx"),
                    "engine": os.path.join(weights_dir, "stgcn_relabel_v1.engine"),
                    "input_name": "coords",
                },
                "pc3d_tier3_gd2_v1": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_tier3_gd2_v1.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_tier3_gd2_v1.engine"),
                    "input_name": "heatmap",
                },
                "pc3d_dt3_gd2_v1": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_dt3_gd2_v1.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_dt3_gd2_v1.engine"),
                    "input_name": "heatmap",
                },
                "stgcn_gd2_v1": {
                    "onnx": os.path.join(weights_dir, "stgcn_gd2_v1.onnx"),
                    "engine": os.path.join(weights_dir, "stgcn_gd2_v1.engine"),
                    "input_name": "coords",
                },
                "pc3d_tier3_gd2_v2": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_tier3_gd2_v2.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_tier3_gd2_v2.engine"),
                    "input_name": "heatmap",
                },
                "pc3d_dt3_gd2_v2": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_dt3_gd2_v2.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_dt3_gd2_v2.engine"),
                    "input_name": "heatmap",
                },
                "stgcn_gd2_v2": {
                    "onnx": os.path.join(weights_dir, "stgcn_gd2_v2.onnx"),
                    "engine": os.path.join(weights_dir, "stgcn_gd2_v2.engine"),
                    "input_name": "coords",
                },
                "pc3d_tier3_gd2_story_v1": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_tier3_gd2_story_v1.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_tier3_gd2_story_v1.engine"),
                    "input_name": "heatmap",
                },
                "pc3d_dt3_gd2_story_v1": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_dt3_gd2_story_v1.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_dt3_gd2_story_v1.engine"),
                    "input_name": "heatmap",
                },
                "stgcn_gd2_story_v1": {
                    "onnx": os.path.join(weights_dir, "stgcn_gd2_story_v1.onnx"),
                    "engine": os.path.join(weights_dir, "stgcn_gd2_story_v1.engine"),
                    "input_name": "coords",
                },
                "pc3d_tier3_gd2_story_v2": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_tier3_gd2_story_v2.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_tier3_gd2_story_v2.engine"),
                    "input_name": "heatmap",
                },
                "pc3d_dt3_gd2_story_v2": {
                    "onnx": os.path.join(weights_dir, "poseconv3d_dt3_gd2_story_v2.onnx"),
                    "engine": os.path.join(weights_dir, "poseconv3d_dt3_gd2_story_v2.engine"),
                    "input_name": "heatmap",
                },
                "stgcn_gd2_story_v2": {
                    "onnx": os.path.join(weights_dir, "stgcn_gd2_story_v2.onnx"),
                    "engine": os.path.join(weights_dir, "stgcn_gd2_story_v2.engine"),
                    "input_name": "coords",
                },
            }

            # Auto-compile engines if missing
            for key in [self.tier1_key, self.tier2_key, self.tier3_key]:
                cfg = engine_configs[key]
                ensure_engine(cfg["onnx"], cfg["engine"], workspace_gb=1.0)

            # Load reference data and instantiate TensorRT engines
            self.models = {}
            for key in [self.tier1_key, self.tier2_key, self.tier3_key]:
                pt_meta = load_model_instance(key, self.device)
                cfg = engine_configs[key]
                trt_model = TensorRTActionModel(
                    engine_path=cfg["engine"],
                    input_name=cfg["input_name"],
                    device=str(self.device),
                    onnx_path=cfg["onnx"],
                )
                self.models[key] = {
                    "model": trt_model,
                    "mu_0": pt_meta["mu_0"],
                    "mu_c": pt_meta["mu_c"],
                    "inv_Sigma_0": pt_meta["inv_Sigma_0"],
                    "inv_Sigma_c": pt_meta["inv_Sigma_c"],
                    "tau": pt_meta["tau"],
                    "score_mode": pt_meta.get("score_mode", "rmd"),
                    "logit_mean": float(pt_meta.get("logit_mean", 0.0)),
                    "logit_std": float(pt_meta.get("logit_std", 1.0)),
                    "rmd_mean": float(pt_meta.get("rmd_mean", 0.0)),
                    "rmd_std": float(pt_meta.get("rmd_std", 1.0)),
                    "hybrid_w_logit": float(pt_meta.get("hybrid_w_logit", 0.5)),
                    "gd2_w": pt_meta["gd2_w"].to(self.device).float().contiguous() if pt_meta.get("gd2_w") is not None else None,
                    "gd2_b": float(pt_meta.get("gd2_b", 0.0)),
                    "gd2_mean": float(pt_meta.get("gd2_mean", 0.0)),
                    "gd2_std": float(pt_meta.get("gd2_std", 1.0)),
                    "tri_weights": pt_meta.get("tri_weights", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
                    "ema_alpha": float(pt_meta.get("ema_alpha", 1.0)),
                    "story_cbn": pt_meta.get("story_cbn"),
                    "rmd_mu_all": torch.cat([pt_meta["mu_0"].reshape(1, -1), pt_meta["mu_c"]], dim=0).to(self.device).float().contiguous(),
                    "rmd_inv_all": torch.cat([pt_meta["inv_Sigma_0"].unsqueeze(0), pt_meta["inv_Sigma_c"]], dim=0).to(self.device).float().contiguous(),
                    "requires_heatmap": pt_meta["requires_heatmap"],
                }

            print("           -> All 3 Cascade Tiers Loaded & Locked in TensorRT.")

        self.ema_alpha = float(self.models[self.tier1_key].get("ema_alpha", 1.0))
        self.story_cbn = self.models[self.tier1_key].get("story_cbn")
        self._story_cbn_np = None
        if self.story_cbn is not None:
            self._story_cbn_np = {
                k: (v.detach().cpu().numpy().astype(np.float32) if isinstance(v, torch.Tensor) else v)
                for k, v in self.story_cbn.items()
                if k not in ("ridge_w", "ridge_b")
            }
        self._ema_margin: Optional[float] = None
        self._prev_s25: Optional[np.ndarray] = None

    def reset_temporal_state(self):
        self._ema_margin = None
        self._prev_s25 = None

    def _eval_story_cbn_from_s25(self, s25_raw: np.ndarray) -> float:
        """Ultra-fast (~15 us) CPU numpy 25-concept Temporal Story-CBN MLP from GPU-projected s25_raw (25,)."""
        cfg = self._story_cbn_np
        s = np.clip(s25_raw, 0.0, 1.0)
        sp = s if self._prev_s25 is None else self._prev_s25
        self._prev_s25 = s.copy()

        is_v, pagg, intent, act, benign, force, wvis = s[0], s[2], s[3], s[4], s[5], s[6], s[7]
        ph_none, ph_prep, ph_act, ph_rec, ph_look = s[8], s[9], s[10], s[11], s[12]
        cls_norm = s[13]
        cls_max_att = float(s[14:20].max())
        sev_margin = (s[23] + s[24]) - (s[20] + s[21])

        x = np.empty(46, dtype=np.float32)
        x[:25] = s25_raw
        x[25] = pagg * (1.0 - benign)
        x[26] = force * intent
        x[27] = act * min(1.0, max(0.0, 1.0 - ph_prep - ph_rec))
        x[28] = benign * (1.0 - intent) * (1.0 - act)
        x[29] = intent * act * (1.0 - force)
        x[30] = ph_look * (1.0 - benign)
        x[31] = (ph_act + ph_look) - (ph_none + ph_prep + ph_rec)
        x[32] = intent * (1.0 - cls_norm)
        x[33] = force * pagg * act * (1.0 - benign)
        x[34] = sev_margin
        x[35] = wvis * act
        x[36] = cls_max_att
        x[37] = sp[9] * act
        x[38] = min(sp[4], act)
        x[39] = min(sp[3], intent)
        x[40] = max(0.0, force - sp[6]) * intent
        x[41] = ph_rec * (1.0 - act)
        x[42] = max(0.0, ph_rec - sp[11]) * (1.0 - act)
        x[43] = 0.5 * (sp[5] + benign)
        x[44] = act - sp[4]
        x[45] = 0.5 * (sp[0] + is_v)

        xn = (x - cfg["scaler_mean"]) / cfg["scaler_scale"]
        h = np.maximum(0.0, xn @ cfg["mlp_w0"] + cfg["mlp_b0"])
        h = np.maximum(0.0, h @ cfg["mlp_w1"] + cfg["mlp_b1"])
        logit = float(np.clip((h @ cfg["mlp_w2"] + cfg["mlp_b2"])[0], -11.512915, 11.512915))
        return (logit - float(cfg["mlp_mean"])) / float(cfg["mlp_std"])

    def _eval_components(self, model_key: str, tensor_input: torch.Tensor):
        item = self.models[model_key]
        with torch.no_grad():
            logits, feats = item["model"](tensor_input, return_features=True)
            logit_z = (logits.float().reshape(-1) - item["logit_mean"]) / item["logit_std"]
            rmd_z = (self._fast_rmd(feats, item) - item["rmd_mean"]) / item["rmd_std"]
            if item.get("gd2_w") is not None:
                gd2_raw = torch.matmul(feats.float(), item["gd2_w"]) + item["gd2_b"]
                gd2_z = (gd2_raw.reshape(-1) - item["gd2_mean"]) / item["gd2_std"]
            else:
                gd2_z = torch.zeros_like(logit_z)
            return logit_z, rmd_z, gd2_z, feats

    @staticmethod
    def _fast_rmd(feats: torch.Tensor, item: Dict) -> torch.Tensor:
        if feats.shape[0] == 1 and "rmd_mu_all" in item:
            diff = feats.float() - item["rmd_mu_all"]  # (1+C, D)
            d = (torch.bmm(item["rmd_inv_all"], diff.unsqueeze(-1)).squeeze(-1) * diff).sum(dim=-1)
            return (d[0] - d[1:].min()).unsqueeze(0)
        rmd_raw, _, _ = compute_relative_mahalanobis_distance(
            feats, item["mu_0"], item["mu_c"], item["inv_Sigma_0"], item["inv_Sigma_c"]
        )
        return rmd_raw.float().reshape(-1)

    def _eval_margins(self, model_key: str, tensor_input: torch.Tensor) -> torch.Tensor:
        """Returns 1D tensor of per-clip score margins (score - tau) for the given model."""
        item = self.models[model_key]
        with torch.no_grad():
            logits, feats = item["model"](tensor_input, return_features=True)
            mode = item.get("score_mode")
            if mode == "logit":
                sc = (logits.float().reshape(-1) - item["logit_mean"]) / item["logit_std"]
            elif mode == "hybrid":
                logit_z = (logits.float().reshape(-1) - item["logit_mean"]) / item["logit_std"]
                rmd_z = (self._fast_rmd(feats, item) - item["rmd_mean"]) / item["rmd_std"]
                wl = item.get("hybrid_w_logit", 0.5)
                sc = wl * logit_z + (1.0 - wl) * rmd_z
            elif mode == "tri_gd2":
                logit_z = (logits.float().reshape(-1) - item["logit_mean"]) / item["logit_std"]
                rmd_z = (self._fast_rmd(feats, item) - item["rmd_mean"]) / item["rmd_std"]
                gd2_raw = torch.matmul(feats.float(), item["gd2_w"]) + item["gd2_b"]
                gd2_z = (gd2_raw.reshape(-1) - item["gd2_mean"]) / item["gd2_std"]
                wl, wr, wg = item["tri_weights"]
                sc = wl * logit_z + wr * rmd_z + wg * gd2_z
            elif mode == "logit_gd2":
                logit_z = (logits.float().reshape(-1) - item["logit_mean"]) / item["logit_std"]
                gd2_raw = torch.matmul(feats.float(), item["gd2_w"]) + item["gd2_b"]
                gd2_z = (gd2_raw.reshape(-1) - item["gd2_mean"]) / item["gd2_std"]
                wl = item.get("hybrid_w_logit", 0.5)
                sc = wl * logit_z + (1.0 - wl) * gd2_z
            elif mode == "story_cbn":
                raise ValueError("score_mode='story_cbn' requires Stage2bStaircaseEngine(..., blend=True)")
            else:
                sc = self._fast_rmd(feats, item)
            return sc - item["tau"]

    def _eval_model(self, model_key: str, tensor_input: torch.Tensor) -> float:
        return torch.sigmoid(self._eval_margins(model_key, tensor_input)).item()

    def evaluate_clip(
        self,
        coords: torch.Tensor,
        heatmap: Optional[torch.Tensor] = None
    ) -> Dict:
        """
        Runs the progressive staircase cascade on a single 50-frame clip.

        Args:
            coords: torch.Tensor of shape (1, 2, 50, 17, 1) or (50, 17, 2)
            heatmap: torch.Tensor of shape (1, 17, 50, 56, 56) or None (rasterized on demand)

        Returns:
            Dict containing verdict, resolved_tier, decision_reason, latencies, etc.
        """
        latencies = {}
        t0 = time.perf_counter()

        item1 = self.models[self.tier1_key]
        item2 = self.models[self.tier2_key]
        item3 = self.models[self.tier3_key]

        # Step 1: Rasterize 3D heatmap in VRAM once if needed
        t_prep = time.perf_counter()
        if (item1["requires_heatmap"] or item2["requires_heatmap"] or item3["requires_heatmap"]) and heatmap is None:
            # coords are already torso-normalized by Stage 2a (same input ST-GCN consumes)
            heatmap = rasterize_heatmap_from_coords(coords, device=self.device, normalize=False)
        elif heatmap is not None:
            heatmap = heatmap.to(self.device)
        latencies["prep_heatmap_ms"] = (time.perf_counter() - t_prep) * 1000.0

        coords_dev = coords.to(self.device)
        if coords_dev.dim() == 3:  # (50, 17, 2) -> (1, 2, 50, 17, 1)
            coords_dev = coords_dev.permute(2, 0, 1).unsqueeze(0).unsqueeze(-1)
        elif coords_dev.dim() == 4 and coords_dev.shape[0] == 3:  # (3, 50, 17, 1)
            coords_dev = coords_dev[:2].unsqueeze(0)

        # Fast single-sync GPU path for 3-model blend mode (no early exits -> avoid intermediate .item() stalls)
        if self.blend:
            if self.story_cbn is not None and item1.get("score_mode") == "story_cbn":
                t_t1 = time.perf_counter()
                inp1 = heatmap if item1["requires_heatmap"] else coords_dev
                l1, r1, g1, f1 = self._eval_components(self.tier1_key, inp1)
                latencies["tier1_fwd_ms"] = (time.perf_counter() - t_t1) * 1000.0

                t_t2 = time.perf_counter()
                inp2 = heatmap if item2["requires_heatmap"] else coords_dev
                l2, r2, g2, f2 = self._eval_components(self.tier2_key, inp2)
                latencies["tier2_fwd_ms"] = (time.perf_counter() - t_t2) * 1000.0

                t_t3 = time.perf_counter()
                inp3 = heatmap if item3["requires_heatmap"] else coords_dev
                l3, r3, g3, f3 = self._eval_components(self.tier3_key, inp3)
                f768 = torch.cat([f3.float().reshape(1, -1), f1.float().reshape(1, -1), f2.float().reshape(1, -1)], dim=1)
                s25_t = (torch.matmul(f768, self.story_cbn["ridge_w"]) + self.story_cbn["ridge_b"]).reshape(25)
                sc_out_t = (l1 + l2 + l3) / 3.0
                sc_rmd_t = (r1 + r2 + r3) / 3.0
                sc_gfix_t = (g1 + g2 + g3) / 3.0
                s1_t = (l1 + r1 + g1) / 3.0 - item1["tau"]
                s2_t = (l2 + r2 + g2) / 3.0 - item2["tau"]
                s3_t = (l3 + r3 + g3) / 3.0 - item3["tau"]
                packed = torch.cat([s1_t.reshape(1), s2_t.reshape(1), s3_t.reshape(1), sc_out_t.reshape(1), sc_rmd_t.reshape(1), sc_gfix_t.reshape(1), s25_t]).cpu().numpy()
                sc_mlp = self._eval_story_cbn_from_s25(packed[6:])
                w_out, w_rmd, w_gfix, w_mlp = self._story_cbn_np["quad_weights"]
                m_blend_val = float(w_out * packed[3] + w_rmd * packed[4] + w_gfix * packed[5] + w_mlp * sc_mlp - item1["tau"])
                m_vals = [float(packed[0]), float(packed[1]), float(packed[2]), m_blend_val]
                latencies["tier3_fwd_ms"] = (time.perf_counter() - t_t3) * 1000.0
            else:
                t_t1 = time.perf_counter()
                inp1 = heatmap if item1["requires_heatmap"] else coords_dev
                s1 = self._eval_margins(self.tier1_key, inp1)
                latencies["tier1_fwd_ms"] = (time.perf_counter() - t_t1) * 1000.0

                t_t2 = time.perf_counter()
                inp2 = heatmap if item2["requires_heatmap"] else coords_dev
                s2 = self._eval_margins(self.tier2_key, inp2)
                latencies["tier2_fwd_ms"] = (time.perf_counter() - t_t2) * 1000.0

                t_t3 = time.perf_counter()
                inp3 = heatmap if item3["requires_heatmap"] else coords_dev
                s3 = self._eval_margins(self.tier3_key, inp3)
                m_blend = (s1 + s2 + s3) / 3.0
                m_vals = torch.cat([s1.reshape(1), s2.reshape(1), s3.reshape(1), m_blend.reshape(1)]).cpu().tolist()
                latencies["tier3_fwd_ms"] = (time.perf_counter() - t_t3) * 1000.0

            p1 = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, m_vals[0]))))
            p2 = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, m_vals[1]))))
            m_final = m_vals[3]
            if self.ema_alpha < 0.9999:
                m_final = m_final if self._ema_margin is None else (self.ema_alpha * m_final + (1.0 - self.ema_alpha) * self._ema_margin)
                self._ema_margin = m_final
            p3 = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, m_final))))
            is_threat = (p3 >= self.tau3)
            return {
                "verdict": 1 if is_threat else 0,
                "is_threat": is_threat,
                "resolved_tier": 3,
                "confidence": p3,
                "decision_reason": f"Tier 3 Verdict (p3={p3:.4f} {'ge' if is_threat else 'lt'} tau={self.tau3:.2f})",
                "tier1_prob": p1,
                "tier2_prob": p2,
                "tier3_prob": p3,
                "heatmap_reused": (sum(int(bool(it["requires_heatmap"])) for it in (item1, item2, item3)) >= 2),
                "total_cascade_ms": (time.perf_counter() - t0) * 1000.0,
                "step_latencies": latencies,
            }

        # Step 2: Evaluate Tier 1 (PoseConv3D Tier 3, 598k)
        t_t1 = time.perf_counter()
        inp1 = heatmap if item1["requires_heatmap"] else coords_dev
        s1 = self._eval_margins(self.tier1_key, inp1)
        p1 = torch.sigmoid(s1).item()
        latencies["tier1_fwd_ms"] = (time.perf_counter() - t_t1) * 1000.0

        if p1 < self.p_low1:
            return {
                "verdict": 0,
                "is_threat": False,
                "resolved_tier": 1,
                "confidence": p1,
                "decision_reason": f"Tier 1 Discard (p1={p1:.4f} < {self.p_low1:.2f})",
                "tier1_prob": p1,
                "tier2_prob": None,
                "tier3_prob": None,
                "heatmap_reused": False,
                "total_cascade_ms": (time.perf_counter() - t0) * 1000.0,
                "step_latencies": latencies,
            }
        elif p1 >= self.p_high1:
            return {
                "verdict": 1,
                "is_threat": True,
                "resolved_tier": 1,
                "confidence": p1,
                "decision_reason": f"Tier 1 Alarm (p1={p1:.4f} >= {self.p_high1:.2f})",
                "tier1_prob": p1,
                "tier2_prob": None,
                "tier3_prob": None,
                "heatmap_reused": False,
                "total_cascade_ms": (time.perf_counter() - t0) * 1000.0,
                "step_latencies": latencies,
            }

        # Step 3: Escalate to Tier 2 (PoseConv3D Distilled T3, 598k) - Zero-Copy Heatmap Reuse
        t_t2 = time.perf_counter()
        inp2 = heatmap if item2["requires_heatmap"] else coords_dev
        s2 = self._eval_margins(self.tier2_key, inp2)
        p2 = torch.sigmoid(s2).item()
        latencies["tier2_fwd_ms"] = (time.perf_counter() - t_t2) * 1000.0
        reused2 = bool(item1["requires_heatmap"] and item2["requires_heatmap"])

        if p2 < self.p_low2:
            return {
                "verdict": 0,
                "is_threat": False,
                "resolved_tier": 2,
                "confidence": p2,
                "decision_reason": f"Tier 2 Discard (p2={p2:.4f} < {self.p_low2:.2f})",
                "tier1_prob": p1,
                "tier2_prob": p2,
                "tier3_prob": None,
                "heatmap_reused": reused2,
                "total_cascade_ms": (time.perf_counter() - t0) * 1000.0,
                "step_latencies": latencies,
            }
        elif p2 >= self.p_high2:
            return {
                "verdict": 1,
                "is_threat": True,
                "resolved_tier": 2,
                "confidence": p2,
                "decision_reason": f"Tier 2 Alarm (p2={p2:.4f} >= {self.p_high2:.2f})",
                "tier1_prob": p1,
                "tier2_prob": p2,
                "tier3_prob": None,
                "heatmap_reused": reused2,
                "total_cascade_ms": (time.perf_counter() - t0) * 1000.0,
                "step_latencies": latencies,
            }

        # Step 4: Escalate to Tier 3 (ST-GCN Baseline, 3.01M)
        t_t3 = time.perf_counter()
        inp3 = heatmap if item3["requires_heatmap"] else coords_dev
        s3 = self._eval_margins(self.tier3_key, inp3)
        p3 = torch.sigmoid((s1 + s2 + s3) / 3.0).item() if self.blend else torch.sigmoid(s3).item()
        latencies["tier3_fwd_ms"] = (time.perf_counter() - t_t3) * 1000.0

        is_threat = (p3 >= self.tau3)
        return {
            "verdict": 1 if is_threat else 0,
            "is_threat": is_threat,
            "resolved_tier": 3,
            "confidence": p3,
            "decision_reason": f"Tier 3 Verdict (p3={p3:.4f} {'ge' if is_threat else 'lt'} tau={self.tau3:.2f})",
            "tier1_prob": p1,
            "tier2_prob": p2,
            "tier3_prob": p3,
            "heatmap_reused": (sum(int(bool(it["requires_heatmap"])) for it in (item1, item2, item3)) >= 2),
            "total_cascade_ms": (time.perf_counter() - t0) * 1000.0,
            "step_latencies": latencies,
        }

    def evaluate_video(self, coords_batch: torch.Tensor, heatmaps_batch: Optional[torch.Tensor] = None) -> Dict:
        """
        Runs progressive staircase cascade on a full video represented by a batch of sliding clips.
        Uses sequence-level temporal max-pooling across clips to prevent early exit on pre-attack walking frames.
        """
        t0 = time.perf_counter()
        latencies = {}

        item1 = self.models[self.tier1_key]
        item2 = self.models[self.tier2_key]
        item3 = self.models[self.tier3_key]

        if self.blend and (self.ema_alpha < 0.9999 or (self.story_cbn is not None and item1.get("score_mode") == "story_cbn")):
            self.reset_temporal_state()
            p1_max = p2_max = p3_max = 0.0
            for i in range(coords_batch.shape[0]):
                hm_i = heatmaps_batch[i:i+1] if heatmaps_batch is not None else None
                rc = self.evaluate_clip(coords_batch[i:i+1], heatmap=hm_i)
                p1_max = max(p1_max, float(rc["tier1_prob"]))
                p2_max = max(p2_max, float(rc["tier2_prob"]))
                p3_max = max(p3_max, float(rc["confidence"]))
            verdict = 1 if p3_max >= self.tau3 else 0
            return {
                "verdict": verdict,
                "resolved_tier": 3,
                "confidence": p3_max,
                "p1_max": p1_max,
                "p2_max": p2_max,
                "p3_max": p3_max,
                "decision_reason": f"Tier 3 Story-CBN Verdict (p3_max={p3_max:.4f} {'ge' if verdict else 'lt'} tau={self.tau3:.2f})",
                "heatmap_reused": (sum(int(bool(it["requires_heatmap"])) for it in (item1, item2, item3)) >= 2),
                "total_video_ms": (time.perf_counter() - t0) * 1000.0,
                "step_latencies": latencies,
            }

        # 1. Ensure heatmaps only if required
        t_prep_0 = time.perf_counter()
        if (item1["requires_heatmap"] or item2["requires_heatmap"] or item3["requires_heatmap"]):
            if heatmaps_batch is None:
                heatmaps_batch = torch.cat([
                    rasterize_heatmap_from_coords(coords_batch[i], device=self.device, normalize=False)
                    for i in range(coords_batch.shape[0])
                ], dim=0)
            else:
                heatmaps_batch = heatmaps_batch.to(self.device)
        latencies["prep_heatmap_ms"] = (time.perf_counter() - t_prep_0) * 1000.0

        coords_batch = coords_batch.to(self.device)
        if coords_batch.dim() == 4 and coords_batch.shape[1] == 3:  # (B, 3, 50, 17, 1) -> (B, 2, 50, 17, 1)
            coords_batch = coords_batch[:, :2]

        # 2. Tier 1 Forward (PoseConv3D Tier 3, 598k)
        t_t1_0 = time.perf_counter()
        inp1 = heatmaps_batch if item1["requires_heatmap"] else coords_batch
        s1 = self._eval_margins(self.tier1_key, inp1)
        p1_max = torch.sigmoid(s1).max().item()
        latencies["tier1_fwd_ms"] = (time.perf_counter() - t_t1_0) * 1000.0

        if not self.blend:
            if p1_max < self.p_low1:
                return {
                    "verdict": 0,
                    "resolved_tier": 1,
                    "confidence": p1_max,
                    "p1_max": p1_max,
                    "p2_max": None,
                    "p3_max": None,
                    "decision_reason": f"Tier 1 Discard (p1_max={p1_max:.4f} < {self.p_low1:.2f})",
                    "heatmap_reused": False,
                    "total_video_ms": (time.perf_counter() - t0) * 1000.0,
                    "step_latencies": latencies
                }
            elif p1_max >= self.p_high1:
                return {
                    "verdict": 1,
                    "resolved_tier": 1,
                    "confidence": p1_max,
                    "p1_max": p1_max,
                    "p2_max": None,
                    "p3_max": None,
                    "decision_reason": f"Tier 1 Alarm (p1_max={p1_max:.4f} >= {self.p_high1:.2f})",
                    "heatmap_reused": False,
                    "total_video_ms": (time.perf_counter() - t0) * 1000.0,
                    "step_latencies": latencies
                }

        # 3. Escalate to Tier 2 (PoseConv3D Distilled T3, 598k) - Zero-Copy Heatmap Reuse
        t_t2_0 = time.perf_counter()
        inp2 = heatmaps_batch if item2["requires_heatmap"] else coords_batch
        s2 = self._eval_margins(self.tier2_key, inp2)
        p2_max = torch.sigmoid(s2).max().item()
        latencies["tier2_fwd_ms"] = (time.perf_counter() - t_t2_0) * 1000.0

        if not self.blend:
            if p2_max < self.p_low2:
                return {
                    "verdict": 0,
                    "resolved_tier": 2,
                    "confidence": p2_max,
                    "p1_max": p1_max,
                    "p2_max": p2_max,
                    "p3_max": None,
                    "decision_reason": f"Tier 2 Discard (p2_max={p2_max:.4f} < {self.p_low2:.2f})",
                    "heatmap_reused": bool(item1["requires_heatmap"] and item2["requires_heatmap"]),
                    "total_video_ms": (time.perf_counter() - t0) * 1000.0,
                    "step_latencies": latencies
                }
            elif p2_max >= self.p_high2:
                return {
                    "verdict": 1,
                    "resolved_tier": 2,
                    "confidence": p2_max,
                    "p1_max": p1_max,
                    "p2_max": p2_max,
                    "p3_max": None,
                    "decision_reason": f"Tier 2 Alarm (p2_max={p2_max:.4f} >= {self.p_high2:.2f})",
                    "heatmap_reused": bool(item1["requires_heatmap"] and item2["requires_heatmap"]),
                    "total_video_ms": (time.perf_counter() - t0) * 1000.0,
                    "step_latencies": latencies
                }

        # 4. Escalate to Tier 3 (ST-GCN Baseline, 3.01M)
        t_t3_0 = time.perf_counter()
        inp3 = heatmaps_batch if item3["requires_heatmap"] else coords_batch
        s3 = self._eval_margins(self.tier3_key, inp3)
        p3_max = torch.sigmoid((s1 + s2 + s3) / 3.0).max().item() if self.blend else torch.sigmoid(s3).max().item()
        latencies["tier3_fwd_ms"] = (time.perf_counter() - t_t3_0) * 1000.0

        verdict = 1 if p3_max >= self.tau3 else 0
        return {
            "verdict": verdict,
            "resolved_tier": 3,
            "confidence": p3_max,
            "p1_max": p1_max,
            "p2_max": p2_max,
            "p3_max": p3_max,
            "decision_reason": f"Tier 3 Verdict (p3_max={p3_max:.4f} {'ge' if verdict else 'lt'} tau={self.tau3:.2f})",
            "heatmap_reused": (sum(int(bool(it["requires_heatmap"])) for it in (item1, item2, item3)) >= 2),
            "total_video_ms": (time.perf_counter() - t0) * 1000.0,
            "step_latencies": latencies
        }
