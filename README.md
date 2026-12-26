# Real-Time AI Violence Detection System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-orange.svg)](https://pytorch.org/)
[![YOLO26](https://img.shields.io/badge/YOLO-26n%20Story--Context-green.svg)](https://docs.ultralytics.com/)
[![TensorRT FP16](https://img.shields.io/badge/TensorRT-FP16%20CUDA%20Graphs-76B900.svg)](https://developer.nvidia.com/tensorrt)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All%20Rights%20Reserved-red.svg)](LICENSE)

## What This Project Is About

Automated assault detection on live CCTV is much harder than classifying trimmed online clips. A real edge monitor has to run continuously on constrained GPUs without burning idle compute or host RAM, ignore everyday handheld lookalikes (phones, pens, wallets, remotes), distinguish violent strike kinematics from ordinary arm movements on real camera geometry, and execute fast at batch size 1.

In this project, we built, audited, compressed, and benchmarked a **three-stage hierarchical edge-AI pipeline** (validated on bladed-weapon assaults) that stays lightweight at **3 FPS** while idle and escalates to **30 FPS** pose tracking and biomechanical action reasoning only when a moving weapon is plausibly in a person's hand.

> **Full Technical Record:** This repository is the clean code and documentation showcase distilled from our 12-month R&D project (Jan–Dec 2026, 217 development commits). For complete experimental logs, all 28 engineering reports, ablation matrices, and negative results, see [`reports/FINAL_PROJECT_SUMMARY.md`](reports/FINAL_PROJECT_SUMMARY.md). Private lab recordings, datasets, and weight binaries are excluded.

---

## How Our Pipeline Works

![Real-Time AI Violence Detection Pipeline](assets/inference_pipeline.png)

1. **Always-On Ingestion & Ring Buffer (`src/pipeline_buffer.py`):** Live 30 FPS frames stream into a 1,200-frame hybrid ring buffer (64 hot raw frames + asynchronous SIMD TurboJPEG cold storage) so we keep 40 seconds of lookback in **~188.5 MB** instead of 7.46 GB.
2. **Stage 1 — Story-Context Weapon Screening (`src/stage1_detector.py`):** Scans 1 in 10 frames (3 FPS) at `384×640` in TensorRT FP16 via our direct `TRTCudaGraphRunner`, using a `YOLO26x`-distilled `YOLO26n` model with an explicit `phone` confuser class and training-only P3 local + P4 `3×` hand/wrist grip context heads (plus a `1.70M` P5-removed P3+P4 alternative).
3. **Spatiotemporal Plausibility Gates (`src/weapon_gate.py`):** Before Stage 2 runs, a per-track 3-hit `WeaponMotionGate` filters out stationary background objects and 1–2 frame confuser flickers; before action scoring, `weapon_in_hand` discards clips where no detected weapon is within `0.5` torso lengths of a tracked wrist.
4. **Stage 2a — Actor-Locked Pose Tracking (`src/stage2a_pose_tracker.py`):** When armed, a `YOLO26x-pose`-distilled `YOLO26n-pose` FP16 engine + direct `BYTETracker` extracts 17 COCO keypoints across 50-frame sliding windows (`stride=10`, 80% cached reuse, torso-scale normalized, zero-drop cold-start catch-up).
5. **Stage 2b — Story-Structured Action Ensemble & Temporal Story-CBN (`src/stage2b_staircase.py`):** Three lightweight models (`PoseConv3D T3`, RKD-distilled `PoseConv3D DT3`, and `ST-GCN`) run in TensorRT FP16 CUDA Graphs, feeding a fast batched RMD + **25-concept Temporal Story-CBN** readout with causal EMA (`α=0.75`), calibrated strictly on held-out normal windows (`normal_q99`).

---

## What We Built & Achieved

| Pillar | What We Did | Key Verified Outcome |
| :--- | :--- | :--- |
| **Real-Time Edge Runtime** | Built hybrid TurboJPEG ring buffer, keypoint caching, direct `BYTETracker` actor locking, and wired production CUDA Graphs (`src/trt_runner.py`) across all 3 stages | **-97.5% buffer RAM** (`7,464 → 188.5 MB`), **0 dropped frames**, **0 ID swaps**, **1.54–2.43×** Stage 1 & **1.52–1.80×** Stage 2a E2E speedup with exact numerical parity |
| **Stage 1 Confuser-Aware Detection** | Fixed Ultralytics `8.4.9` optimizer regression & KD `one2one` duplicate-box bug, audited 4,418 train frames via OOF/TracIn/RoI triage, and distilled 16-metric **Story-Context GD2** (P3 local + P4 `3×` grip context) | **`stage1_26n_story_v2_nogrip`**: `GT1 78.31%` (`2` OOD), `GTv2 81.10%` (`90.6%` P, `6` OOD), `LabGT 86.58%` (`78.4%` hidden); `1.70M` P3+P4 alt reaches `81.5%` hidden & `11` raw confuser hits |
| **Spatiotemporal Gating** | Replaced flat 2-hit arming with per-track 3-hit `WeaponMotionGate` (`max_move=6.0`) + torso-normalized `weapon_in_hand` (`≤0.5` torso) | **100% confuser rejection** (`0/10` phone/pen/wallet/remote takes alarmed), **0** false drops on held knives, **0** alarms on `042_put_down_table` |
| **Stage 2b Frame-Exact & Story-CBN** | Frame-exact relabeled 358 real recordings (853 events), then added GD2 5-cluster Story-Structured Triplet + **25-concept Temporal Story-CBN** (`gd2_story_v2`, zero ONNX/TRT graph change) | 3-seed `test14` AUC **`0.9604`** (`best_f1 0.880`, `-25%` FA), `99.97%` PT–TRT parity, **`~3.96 ms`/clip** RTX 3090; 24-take raw-video TRT E2E **`178/184 (96.74%)`** (`test31 41/42`, `test14 137/142`, `-17%` FD clips vs `gd2_v2`) |
| **Ampere Edge Compression Study** | Benchmarked 34 engines across RTX 3090, RTX 3050 (6 GB), and Jetson AGX Orin (`MODE_50W`), plus P5 scale pruning (`1.70M` / `0.57M`) and `pose_stride=2` (`-39%` FLOPs at 0% catch loss) | Proved dense FP16 super-teacher `YOLO26n` + CUDA Graphs beats batch-1 INT8 Q/DQ & width pruning; **5.31–6.84 ms** combined AGX Orin pure-GPU budget (**146–188 FPS**) |

---

## Quick Start & Repository Map

Place your `.onnx` blueprints or `.pt`/`.pth` checkpoints in `weights/` (see [`weights/README.md`](weights/README.md) for exact filenames; TensorRT engines auto-build on first launch):

```bash
# TensorRT FP16 + CUDA Graphs (default: stage1_26n_story_v2_nogrip @0.20 + gd2_story_v2)
run_webcam_tensorrt.bat

# PyTorch fallback (GPU or CPU)
run_webcam_pytorch.bat

# Dry-run verification or selecting alternative registered model sets
python src/inference_production_pipeline.py --dry-run --backend tensorrt
python src/inference_production_pipeline.py --source 0 --backend tensorrt \
  --stage1-weights weights/stage1_hc_story_v2_2ep.engine --stage2-models gd2_story_v1
```

| Path | What's Inside |
| :--- | :--- |
| `src/` | Production pipeline (`inference_production_pipeline.py`), `TRTCudaGraphRunner` (`trt_runner.py`), Stage 1/2a/2b engines, per-track weapon gates, TurboJPEG ring buffer, TRT builder, GPU letterbox |
| `models/` | `PoseConv3D`, `ST-GCN`, `CTR-GCN`, `SkateFormer`, and Story-CBN ensemble registry (`ensemble_super.py`) |
| `scripts/` | 24-take raw-video E2E harness (`bench_full_pipeline_e2e.py`), ONNX exporter, RTX 3050 & Jetson AGX Orin TRT benchmarks, pipeline diagram generator |
| `tests/` | Unit tests for Stage 2b Story-CBN / blend / guards (`test_stage2_blend.py`), GPU preprocessing, and worker guards |
| `weights/` | Expected weights & ONNX blueprint manifest ([`weights/README.md`](weights/README.md)) |
| `reports/` | Full 12-month technical summary, ablations, negative findings, and report index ([`FINAL_PROJECT_SUMMARY.md`](reports/FINAL_PROJECT_SUMMARY.md)) |

---

## Honest Scope & Open Limitations

- **Single-Room / Single-Actor Domain:** Lab training and test takes share one indoor room, primary actor, and primary knife (with `test31` on a separate day); multi-room, multi-actor, and multi-weapon generalization is not yet measured.
- **Knife-in-Hand Benign False Alarms:** While non-weapon confusers trigger `0/10` alarms, moving a real knife during benign gestures still emits `~1.0–1.5 FA/min` from Stage 2b.
- **Physical Edge E2E Verification:** Production `TRTCudaGraphRunner` and Story-Context GD2 models are verified end-to-end on RTX 3090; physical Jetson AGX Orin / Orin Nano full-pipeline timing and edge-service hardening (RTSP failover, watchdog, TLS alerting) are planned next.

---

## Publication Status & License

- **Preprint in Preparation:** A full IEEE-format technical manuscript covering the architecture, data-centric audits, Story-Context GD2 distillation, negative ablations, and 34-model Ampere edge compression study is in preparation for preprint release.
- **License:** Copyright © 2026 Doan Phu Nguyen — **All Rights Reserved (Evaluation and Review Only)** while the manuscript is in preparation. Reviewing this codebase for hiring or academic evaluation is welcome; redistribution or reuse requires written permission (see [`LICENSE`](LICENSE)).
