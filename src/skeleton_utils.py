"""
Universal Kinematic Signal Processing & Normalization Utilities
Master Shared Module for Hierarchical Threat Detection & Edge AI.

Features:
- Interpolation of dropped / missing joint detections.
- 1D Gaussian temporal smoothing for joint coordinate trajectories.
- Torso-Scale Invariant Centroid Normalization (L_torso = ||mid_shoulder - mid_hip||).
- Dual Support for NumPy ndarrays and PyTorch tensors.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch


def interpolate_missing_joints(keypoints_sequence):
    """
    Linearly interpolates dropped/missing keypoints (0, 0) across the temporal dimension.
    
    Args:
        keypoints_sequence (np.ndarray or torch.Tensor): Shape (T, V, 2)
    Returns:
        np.ndarray: Cleaned keypoint array with continuous trajectories.
    """
    if isinstance(keypoints_sequence, torch.Tensor):
        cleaned = keypoints_sequence.detach().cpu().numpy().copy()
        is_torch = True
    else:
        cleaned = np.array(keypoints_sequence, copy=True)
        is_torch = False

    T, V, C = cleaned.shape
    for v in range(V):
        for c in range(C):
            series = cleaned[:, v, c]
            missing = np.where(series == 0)[0]
            valid = np.where(series != 0)[0]

            if len(missing) > 0 and len(valid) > 1:
                series[missing] = np.interp(missing, valid, series[valid])
            elif len(missing) > 0 and len(valid) == 1:
                series[missing] = series[valid[0]]
            cleaned[:, v, c] = series

    return torch.from_numpy(cleaned).float() if is_torch else cleaned


def smooth_kinematics(keypoints_sequence, sigma=1.0):
    """
    Applies 1D Gaussian temporal smoothing along the time axis to suppress high-frequency noise.
    """
    if isinstance(keypoints_sequence, torch.Tensor):
        smoothed = keypoints_sequence.detach().cpu().numpy().copy()
        is_torch = True
    else:
        smoothed = np.array(keypoints_sequence, copy=True)
        is_torch = False

    T, V, C = smoothed.shape
    for v in range(V):
        for c in range(C):
            if np.any(smoothed[:, v, c]):
                smoothed[:, v, c] = gaussian_filter1d(smoothed[:, v, c], sigma=sigma, mode="nearest")

    return torch.from_numpy(smoothed).float() if is_torch else smoothed


def normalize_skeleton_clip(keypoints_sequence, eps=1e-6):
    """
    Performs centroid centering AND torso-scale normalization.
    
    1. Subtracts frame-level mean centroid across visible joints.
    2. Computes torso length L_torso = ||mid_shoulder - mid_hip||:
       - COCO 17 Keypoints: Left Shoulder (5), Right Shoulder (6), Left Hip (11), Right Hip (12)
    3. Scales coordinates by (L_torso + eps).
    4. Robust fallback to 0.5 * bbox_diagonal if shoulder or hip keypoints are occluded.
    
    Supports both NumPy arrays and PyTorch tensors.
    """
    if isinstance(keypoints_sequence, torch.Tensor):
        return _normalize_skeleton_clip_torch(keypoints_sequence, eps=eps)
    else:
        return _normalize_skeleton_clip_numpy(keypoints_sequence, eps=eps)


def _normalize_skeleton_clip_numpy(keypoints_sequence, eps=1e-6):
    normed = np.zeros_like(keypoints_sequence, dtype=np.float32)
    T = keypoints_sequence.shape[0]

    for t in range(T):
        frame_skel = keypoints_sequence[t]
        valid_mask = np.sum(np.abs(frame_skel), axis=-1) > 1e-6
        if not np.any(valid_mask):
            continue

        valid_pts = frame_skel[valid_mask]
        centroid = np.mean(valid_pts, axis=0)
        centered = frame_skel - centroid

        has_l_sh = valid_mask[5] if len(valid_mask) > 5 else False
        has_r_sh = valid_mask[6] if len(valid_mask) > 6 else False
        has_l_hip = valid_mask[11] if len(valid_mask) > 11 else False
        has_r_hip = valid_mask[12] if len(valid_mask) > 12 else False

        scale = None
        if (has_l_sh or has_r_sh) and (has_l_hip or has_r_hip):
            if has_l_sh and has_r_sh:
                mid_sh = (frame_skel[5] + frame_skel[6]) / 2.0
            elif has_l_sh:
                mid_sh = frame_skel[5]
            else:
                mid_sh = frame_skel[6]

            if has_l_hip and has_r_hip:
                mid_hip = (frame_skel[11] + frame_skel[12]) / 2.0
            elif has_l_hip:
                mid_hip = frame_skel[11]
            else:
                mid_hip = frame_skel[12]

            l_torso = np.linalg.norm(mid_sh - mid_hip)
            if l_torso > 10.0:  # Minimum valid torso length in pixels
                scale = l_torso

        # Fallback to bounding box diagonal
        if scale is None:
            bbox_min = np.min(valid_pts, axis=0)
            bbox_max = np.max(valid_pts, axis=0)
            bbox_diag = np.linalg.norm(bbox_max - bbox_min)
            if bbox_diag > 10.0:
                scale = bbox_diag * 0.5
            else:
                scale = 100.0  # Safe default scale to prevent division explosion

        normed[t][valid_mask] = centered[valid_mask] / (scale + eps)

    return normed


def _normalize_skeleton_clip_torch(keypoints_sequence, eps=1e-6):
    normed = torch.zeros_like(keypoints_sequence)
    T = keypoints_sequence.shape[0]

    for t in range(T):
        frame_skel = keypoints_sequence[t]
        valid_mask = torch.sum(torch.abs(frame_skel), dim=-1) > 1e-6
        if not torch.any(valid_mask):
            continue

        valid_pts = frame_skel[valid_mask]
        centroid = torch.mean(valid_pts, dim=0)
        centered = frame_skel - centroid

        has_l_sh = valid_mask[5].item() if len(valid_mask) > 5 else False
        has_r_sh = valid_mask[6].item() if len(valid_mask) > 6 else False
        has_l_hip = valid_mask[11].item() if len(valid_mask) > 11 else False
        has_r_hip = valid_mask[12].item() if len(valid_mask) > 12 else False

        scale = None
        if (has_l_sh or has_r_sh) and (has_l_hip or has_r_hip):
            if has_l_sh and has_r_sh:
                mid_sh = (frame_skel[5] + frame_skel[6]) / 2.0
            elif has_l_sh:
                mid_sh = frame_skel[5]
            else:
                mid_sh = frame_skel[6]

            if has_l_hip and has_r_hip:
                mid_hip = (frame_skel[11] + frame_skel[12]) / 2.0
            elif has_l_hip:
                mid_hip = frame_skel[11]
            else:
                mid_hip = frame_skel[12]

            l_torso = torch.norm(mid_sh - mid_hip)
            if l_torso > 10.0:
                scale = l_torso

        if scale is None:
            bbox_min = torch.min(valid_pts, dim=0).values
            bbox_max = torch.max(valid_pts, dim=0).values
            bbox_diag = torch.norm(bbox_max - bbox_min)
            if bbox_diag > 10.0:
                scale = bbox_diag * 0.5
            else:
                scale = torch.tensor(100.0, device=frame_skel.device)

        normed[t][valid_mask] = centered[valid_mask] / (scale + eps)

    return normed
