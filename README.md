# Real-Time AI Violence Detection System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-orange.svg)](https://pytorch.org/)
[![YOLO26](https://img.shields.io/badge/YOLO-26n%20Distilled-green.svg)](https://docs.ultralytics.com/)
[![TensorRT FP16](https://img.shields.io/badge/TensorRT-FP16%20384x640-76B900.svg)](https://developer.nvidia.com/tensorrt)
[![ONNX](https://img.shields.io/badge/ONNX-Opset%2017-005CED.svg)](https://onnx.ai/)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All%20Rights%20Reserved-red.svg)](LICENSE)

A real-time, three-stage computer-vision pipeline (designed for edge GPU deployment) that detects violent assaults from live video streams (validated on bladed-weapon threats) using **YOLO26x-distilled YOLO26n** weapon & pose models, **per-track spatiotemporal weapon plausibility gating**, and a **3-model `PoseConv3D + ST-GCN` action ensemble (`relabel_v1`)** running in **TensorRT FP16 (`384×640`)**.

> **Project Scope:** This repository is a clean code, architecture, and benchmark showcase distilled from an 11-month R&D project (Jan–Dec 2026, 198 development commits; full report in [`reports/FINAL_PROJECT_SUMMARY.md`](reports/FINAL_PROJECT_SUMMARY.md)). Private lab recordings, datasets, and weight binaries are omitted; cross-room, cross-actor, and cross-weapon generalization is not yet evaluated.

### Table of Contents
- [At-a-Glance Final System](#at-a-glance-final-system)
- [1. System Architecture & Pipeline Engineering](#1-system-architecture--pipeline-engineering)
- [2. End-to-End Raw-Video Benchmark](#2-end-to-end-raw-video-benchmark-relabel_v1-tensorrt-fp16)
- [3. Stage 1 Research & Breakthroughs (Weapon Detection)](#3-stage-1-research--breakthroughs-weapon-detection)
- [4. Stage 2 Research & Breakthroughs (Action Recognition)](#4-stage-2-research--breakthroughs-action-recognition)
- [5. Edge Compression & Multi-Hardware Benchmarks](#5-edge-compression-super-teacher-distillation--multi-hardware-benchmarks)
- [6. Repository Structure & Known Limitations](#6-repository-structure--known-limitations)

---

## At-a-Glance Final System

| Component | Baseline Configuration | Key Accuracy / Quality Metric | GPU Speed / Footprint |
| :---: | :---: | :---: | :---: |
| **Stage 1 (`3 FPS`)** | `stage1_yolo26n_kd26x_fp16` (`conf=0.22`, `nms_iou=0.50`, `384×640`) | **74.91%** GT F1 (`84.58%` R, `18` OOD FP); **40.84%** Lab Mean; `1.80%` Phone FA | **1.32 ms** Graph (`2.84 ms` Norm) RTX 3050; **2.21 ms** Graph (`6.75 MB`) AGX Orin |
| **Weapon Gates** | Per-track 3-hit `WeaponMotionGate` (`move>=0.15`, `hits=3`) + `weapon_in_hand` (`<=0.5` torso) | Blocks **22/22 (100%)** confuser hits (`0/10` takes alarmed); **0** false drops on held knives | `< 0.1 ms` CPU overhead |
| **Stage 2a (`30 FPS`)** | `yolo26n-pose_kd26x_fp16` + ByteTrack (`50`-frame window, `stride=10`) | Downstream Val-72 F1 **83.33%** (`+5.91%` vs `26s`); All-145 F1 **74.12%**; `5.62 px` drift | **1.41 ms** Graph (`3.01 ms` Norm) RTX 3050; **2.40 ms** Graph (`8.05 MB`) AGX Orin |
| **Stage 2b (Action)** | `relabel_v1` output blend (`pc3d_tier3` + `pc3d_dt3` + `stgcn`, `normal_q99 = 2.3663`) | Window AUC **0.9447** (`test14`), **0.9641** (`test31`), **0.9782** (`test_confuser`); `<= 0.0007` PT–TRT diff | **3.83 ms**/clip RTX 3090; **0.70 / 0.69 / 0.84 ms** Graph AGX Orin |
| **Full Raw-Video E2E** | Complete 3-stage TensorRT FP16 replay (24 held-out `.avi` takes, `Δ=30` / `1.0 s`) | **`test14` 140/142 (98.6%)**, **`test31` 40/42 (95.2%)**, **`test_confuser` 0/10 (`0.00 FA/min`)** | Combined AGX Orin `MODE_50W` Pure-GPU: **5.31–6.84 ms** Graph (**146–188 FPS**) |

---

## 1. System Architecture & Pipeline Engineering

The pipeline stays idle at **3 FPS** until a moving weapon is confirmed near a tracked person's hand, then triggers **30 FPS** pose and action analysis over an in-memory TurboJPEG ring buffer.

![Real-Time AI Violence Detection Pipeline](assets/inference_pipeline.png)

### Systems Engineering Upgrades (Before vs. After)

| Subsystem | Problem / Before | Solution / After | Measured Impact |
| :---: | :---: | :---: | :---: |
| **Circular Frame Buffer** | 1,200 raw `1080p` NumPy frames (`7,464 MB` RAM; `1,055 MB` at `480p`) | In-memory SIMD TurboJPEG (`Q=85`, `+0.88 ms` ingest) | **~188.5 MB** (`-97.5%` RAM, `39.6×` compression), `1.00000` embedding parity |
| **Pose Sliding Window** | Re-running pose on all 50 frames every 10-frame stride | Keypoint cache in `FrameItem.skeleton` + cold-start strided interpolation (`lag > 15`) | **80% pose reuse** (`40/50` frames), `163 -> 0` dropped frames, backlog `25/73 -> 0/5` |
| **Multi-Person Tracker** | Default BoT-SORT (`34.0 ms`/frame in-pipeline) & naive indexing | ByteTrack threat-actor locking (`src/stage2a_pose_tracker.py`) | **11.5 ms**/frame (`-66%` pose latency), ID swaps **15 -> 0** |
| **Live Camera & UI** | Camera discovery `10–12 s`, GUI freeze `3.5 s`, OpenCV `15.1 FPS` (`waitKey` `15 ms`) | Background camera scan + `timeBeginPeriod(1)` + ROI blending | Discovery **0.14 s**, GUI freeze **0 s**, display **30.0 FPS** (`waitKey` `1.64 ms`) |
| **Weapon Plausibility Gates** | Single-frame static FPs & off-hand detections armed Stage 2 | Per-track 3-hit `WeaponMotionGate` (`src/weapon_gate.py`) + `weapon_in_hand` (`<= 0.5` torso) | **100% (22/22)** confuser hits blocked; **0/2,181** false drops on held knives |

---

## 2. End-to-End Raw-Video Benchmark (`relabel_v1`, TensorRT FP16)

Replayed via [`scripts/bench_full_pipeline_e2e.py`](scripts/bench_full_pipeline_e2e.py) on 24 held-out raw `.avi` recordings (`1920×1440` / `2560×1440` @ 30 FPS deterministic virtual clock, `384×640` TensorRT FP16):

| Split | Gate Version | S1 Dets | Discarded Before 2a | Armed Ep | Clips -> 2a | Hand Gate Drops | Ev Caught (`Δ=30` / `1.0 s`) | FD Clips / Ep (`FA/min`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test14` (12 takes, 14.40m) | Flat 2-hit (`v1`) | 988 | 45 | 21 | 1,533 | 0 | 140/142 (98.6%) | 37 / 9 (0.96) |
| `test14` (12 takes, 14.40m) | **Track 3-hit (`v2`)** | 988 | **60** | 20 | 1,498 | **0** | **140/142 (98.6%)** | 36 / 10 (**1.07**) |
| `test31` (1 take, 3.62m) | Flat 2-hit (`v1`) | 476 | 14 | 1 | 648 | 0 | 40/42 (95.2%) | 12 / 3 (1.56) |
| `test31` (1 take, 3.62m) | **Track 3-hit (`v2`)** | 476 | 12 | 1 | 648 | **0** | **40/42 (95.2%)** | 12 / 3 (**1.56**) |
| `test_confuser` (10 takes, 6.99m) | Flat 2-hit (`v1`) | 22 | 16 (72.7%) | 4 | 45 | 0 | — | 27 / 3 (0.43, 8/10 clean) |
| `test_confuser` (10 takes, 6.99m) | **Track 3-hit (`v2`)** | 22 | **22 (100%)** | **0** | **0** | — | — | **0 / 0 (0.00, 10/10 clean)** |
| `042_put_down_table` *(stress)* | **Track 3-hit (`v2`)** | 114 | **34** (vs 19 `v1`) | **9** | **197** | **10** (`5 far / 5 no_person`) | — | **0 / 0 (0.00)** |

### Failure Attribution, Tolerance Sensitivity & E2E Stage Latencies (RTX 3090)

| Metric / Split | `test14` (142 Events) | `test31` (42 Events) | `test_confuser` (0 Events) | `042_put_down_table` |
| :---: | :---: | :---: | :---: | :---: |
| **Upstream Gate Misses (`S1 / Static / Hand`)** | **0 / 0 / 0** | **0 / 0 / 0** | — | — |
| **Stage 2b Misses (`Δ=30` / `Δ=15` / `Δ=0`)** | 2 / 3 / 8 | 2 / 2 / 2 | — | — |
| **Catch Rate (`Δ=30` / `Δ=15` / `Δ=0`)** | **98.6%** / 97.9% / 93.7% | **95.2%** / 95.2% / 95.2% | — | — |
| **Stage 1 Latency (med / p95 ms per scan)** | 9.57 / 18.25 | 8.38 / 11.34 | 14.51 / 19.59 | 8.64 / 14.69 |
| **Stage 2a Latency (med / p95 ms per frame)** | 9.93 / 13.06 | 10.10 / 13.11 | 8.48 / 16.59 | 9.84 / 12.91 |
| **Stage 2b Latency (med / p95 ms per clip)** | 13.75 / 20.28 | 13.78 / 21.79 | 10.90 / 15.42 | 13.83 / 21.35 |

---

## 3. Stage 1 Research & Breakthroughs (Weapon Detection)

### 3.1 Architecture & Paradigm Ablations (715-Image Test Set, IoU 0.20)

| Version | Method | F1 | Precision | Recall | False Alarms | Latency (RTX 3090) | Outcome |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v4.00 | `YOLO26s` (`@0.45`, `640×640`) | **86.9%** | **89.8%** | 84.2% | **23** | **12.9 ms** | **Kept** |
| v4.10 | `Sa2VA-7B` MLLM + SAM-2 *(~75 imgs)* | 35.3% | 54.5% | 26.1% | 5 | 1,911 ms (`16 GB` VRAM) | Rejected (`148×` slower) |
| v4.20 | `Grounding DINO 1.5` | 30.5% | 31.6% | 29.6% | 154 | 186 ms | Rejected (domain gap) |
| v4.30 | `+ DINOv2` Hand-Contact Guard | 84.1% | 82.4% | 85.8% | 44 (`-84%` OOD) | 33.9 ms | Research ablation only |
| v4.40 | `+ Monocular Depth Filter` | 86.1% | 83.3% | **89.2%** | 43 | 113 ms | Rejected (too slow) |
| v4.50 | Greedy NMS instead of NMS-free | 82.3% | 79.5% | 85.4% | 53 (`+130%`) | 12.5 ms | NMS-free confirmed |
| P2-Head | 23 attempts (`YOLO26s-P2`, stride-4) | 5.0–80.9% | — | — | — | `19.3 ms` (`+73%`) | Rejected (`reg_max` 1 vs 16 mismatch) |

### 3.2 Live-Camera Root Causes & Breakthrough Fixes (Nov 13–26)

| Investigation | Root Cause Discovered | Resolution | Measured Gain |
| :---: | :---: | :---: | :---: |
| **Phone Confusers** | Shipped model flagged phones on `19–61%` of frames; background negatives collapsed recall (`74.2% -> 37.5%`) under BCE + STAL | Explicit 3rd `phone` class + `filter_knife_boxes()` | Preserved recall; Phone 050 FA cut to **1.80%** |
| **`384×640` vs `640×640` Gap** | Original 941 images were `2560×1600`; model memorized exact `0.25×` shrink (`86.9%` @ `0.25×` vs `76.4%` @ `0.24×`) | Verified no scale artifact on 16:9 lab camera; kept `384×640` TRT | `-40%` pixel compute vs `640×640` |
| **Ultralytics `8.4.9` Bug** | Original `train_yolo_distill.py` never used teacher in loss; `8.4.9` switched `auto` optimizer from `MuSGD(lr=0.002)` to `AdamW`/`MuSGD(lr=0.01)` | Pinned `8.4.6` + `MuSGD(lr=0.002)` + `PATIENCE=250` | Exact 5-decimal curve match across 127 epochs; restored `+25 pts` R |
| **KD `one2one` Bug (Nov 20)** | Distilling YOLO26's `one2one` head broke single-box suppression (`127–167` duplicate boxes on matched knives) | Added `nms_iou=0.50` in `stage1_detector.py` | `kdgtNL` recall jumped `79.1% ->` **85.0% @ P=90.3%** |
| **Incomplete Auto-Labels** | Original 715-img GT missed `102` knives (`GTv2`: `240 -> 342`); original train missed `80` (`450 -> 530`); `lab_gt` had `730` white-cart shadow FPs & `41` mislabelled phone boxes | Built `lab_stage1_gt` (`9,055` tiles), visibility split (`1,437` knives), and 2-fold OOF + TracIn + P3/P4 RoI k-NN audit (`81.2%` triage cut -> `lab_gt_clean`, `4,395` imgs) | `kdgtclean` reached **92.4% clear R / 95.8% fast-hand P**; `100%` away-from-hand P (`cover`) |

### 3.3 Stage 1 Model Progression (`384×640`, NMS `0.50` on Retrained)

| Model | Lab Clear R (/925) | Lab All R (/1,437) | Lab All P | Lab Fast-Hand P | GTv2 P / R | Orig GT (715 imgs) P / R / F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shipped `yolo_weapon_distilled` (@0.20) | 84.1% | — | 66.2% | 91.1% | 80.3 / 65.5 (@0.25) | 69.6 / 83.8 (@0.25) |
| `labgtL` plain `YOLO26s` (@0.10) | 90.3% | 80.8% | 92.1% | 93.9% | — | — |
| `kdgtNL` KD `YOLO26s` (@0.20) | 91.9% | 83.0% | **95.7%** | **95.8%** | 85.6 / 76.6 | — |
| `kdgtclean` KD `YOLO26s` (@0.20) | **92.4%** | **84.7%** | 94.9% | **95.8%** | 78.2 / 81.6 | 56.43 / **89.58** / 69.24 (TRT) |
| **`stage1_yolo26n_kd26x_fp16` (@0.22, FINAL)** | — | **40.84% Lab Mean** (`1.80%` Ph050) | — | — | — | **67.22 / 84.58 / 74.91** (`18` OOD FP) |

---

## 4. Stage 2 Research & Breakthroughs (Action Recognition)

### 4.1 Phase 1–2 Backbone, OOD & Cascade Evolution (Initial 148-Clip Validation Split)

| Version | Change / Backbone | F1 | Missed (/33) | False Alarms (/44) | Key Engineering Takeaway |
| :---: | :---: | :---: | :---: | :---: | :---: |
| v1.00–v1.04 | `ST-GCN` + JPEG buffer + `L_torso` + `384×640` + ByteTrack | 0.765 | **2** (from 8) | 17 | `L_torso` fixed distance attenuation; ByteTrack cut ID swaps `15 -> 0` |
| v1.05–v1.08 | Cosine k-NN -> ViM -> ASH-B -> **RMD Gate** | **0.917** | **0** | 6 | Background subtraction in RMD cancelled standing posture variance |
| v2.00–v3.00 | `CTR-GCN` / `PoseConv3D` / `SkateFormer` / `Skeleton-OOD` | 0.901 / 0.867 / 0.788 / 0.713 | 1 / 7 / 7 / 2 | 6 / **1** / 7 / 23 | `PoseConv3D` most precise (`1` FP); `SkateFormer` overfit 297 clips |
| Downscale + RKD | `PoseConv3D` `3.55M -> 598k (T3)` + `ST-GCN -> T3` RKD | **0.886** (T3) | 2 | 6 (T5 `132k`: **0**) | Smaller 3D CNNs generalized better; RKD hit **100%** on winter coats (`16/16`) |
| **v5.10 Cascade** | `pc3d_tier3 -> pc3d_dt3 -> stgcn` (zero-copy heatmap) | **1.000** *(see 4.2)* | 0 | 0 | **77.9%** early exit (`34.8 FPS`, `3.07 ms` median, `-30.3%` Tier 2 latency) |

### 4.2 Live-Camera Post-Mortem & Real-Data Ablations (Oct–Nov)

On the real lab camera, the initial cascade caught **0/23** live attacks and **1/31** on Take 002. Five root causes were isolated and resolved:

| Finding / Experiment | What Went Wrong or Was Tested | Result / Takeaway |
| :---: | :---: | :---: |
| **Validation Artifact (`1.000` F1)** | `Validate` loader read only `Cut-Down` (skipping `39` Thrust, `32` Stab); `19,359` thresholds tuned on test set; normal clips (`360×640` web) vs attacks (`2560×1600` lab) | True live-style `Validate` score was Thrust `16/39`, Stab `26/32`, Cut-Down `29/33` |
| **Double-Normalization & `rmd_reference` Bugs** | Pose coords normalized twice (`19 -> 6` heatmap cells); `rmd_reference` used *all* windows (`72%` attack) instead of normal-only | Fixed heatmap diff to `~3e-6`; normal-only RMD jumped AUC `0.25–0.37 -> 0.767–0.782` |
| **3D Skeleton Simulator (`sim` / `sim3`)** | Synthetic normal + attack clips (`5,530` / `7,180` clips) | Take 002 improved `1/31 ->` **15.3/31 @ 0 FA**, but `Validate` collapsed to `0–2%` |
| **OpenSim 8-Yaw Re-Filming** | Fitted `1,250` original windows to 3D Rajagopal body and re-filmed from 8 yaw angles | Training code verified clean (`0.987–1.000` self-F1), but Take 002 AUC dropped `0.413 -> 0.330` |
| **Real Lab Normals (Nov 14)** | Recorded `train_normal` + `test_*` + confusers (`179`-take plan); cut `1,015` clips (`cut_segments.py`) | Unseen `test14` AUC jumped `0.611` (`nov5`) `-> 0.761` (`clips`) `->` **0.813** (`all`), capped by coarse cuts |

### 4.3 Frame-Exact Relabeling & `relabel_v1` Promotion (Dec 4)

Relabeled all **358 real items** (`271` short clips + `87` lab takes) via 100% AI eye inspection + Pass-2 cross-check across `14,712` windows (`594` flags audited -> `21` additions, `63` boundary fixes, `135` removals), yielding **853 violent events + 76 normal-only items** (`intervals.csv`, exact `[clear_start, violent_end]` 50-frame overlap, no `GUARD`). Retraining on `14,559` training windows produced **`relabel_v1`** (TensorRT FP16 max `\|PT - TRT\| <= 0.000691`, `3.83–3.84 ms`/clip vs `10.85–10.93 ms` PyTorch on RTX 3090):

| Model | Split | Window AUC | `normal_q99` P / R / F1 | `normal_q99` Ev Caught / FA | `best_f1_cal` P / R / F1 (`preFP / postFP`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `live_cascade_shipped` | `test14` | 0.493 | 0.185 / 0.006 / 0.011 | 4/142, 11 FA | — |
| `sim3` *(shipped)* | `test14` | 0.713 | 0.761 / 0.063 / 0.117 | 35/142, 7 FA | 0.617 / 0.685 / 0.649 (`0.604 / 0.381`) |
| `exp_segments_clips` (speed cuts) | `test14` | 0.908 | 0.944 / 0.276 / 0.427 | 87/142, 6 FA | 0.806 / 0.804 / 0.805 (`0.250 / 0.164`) |
| **`relabel_v1` 3-seed** | **`test14`** | **0.943** | **0.918 / 0.697 / 0.792** | **128.0/142, 7.7 FA** | **0.832 / 0.878 / 0.854 (`0.146 / 0.157`)** |
| **`relabel_v1` TRT FP16 (s1)** | **`test14`** | **0.9447** | **0.9184 / 0.7248 / 0.8102** | **128/142, 9 FA** | — |
| `sim3` *(shipped)* | `test31` | 0.747 | 1.000 / 0.007 / 0.014 | 2/41, 0 FA | 0.778 / 0.569 / 0.657 (`0.500 / 0.200`) |
| **`relabel_v1` TRT FP16 (s1)** | **`test31`** | **0.9641** | **0.9444 / 0.6448 / 0.7664** | **40/41, 5 FA** | — |
| `sim3` *(shipped)* | `test_confuser` | 0.854 | 0.242 / 0.020 / 0.037 | 6/54, 9 FA | 0.674 / 0.802 / 0.733 (`0.545 / 0.552`) |
| **`relabel_v1` TRT FP16 (s1)** | **`test_confuser`** | **0.9782** | **0.9222 / 0.8101 / 0.8625** | **51/54, 6 FA** | — |

---

## 5. Edge Compression, Super-Teacher Distillation & Multi-Hardware Benchmarks

Conducted a 12-phase optimization study across RTX 3090 (incl. `batch=10` Orin Nano proxy), **RTX 3050 6 GB (TRT 11.4, 31 engines)**, and **Jetson AGX Orin 64 GB `MODE_50W` (JetPack 5.1.2 / TRT 8.5.2.2, 34 engines)** at `384×640`, `batch=1`:

### 5.1 Compression Methods & Empirical Findings

| Method Tested | Hypothesis / Setup | Measured Outcome | Verdict |
| :---: | :---: | :---: | :---: |
| **GPU Letterbox (`src/gpu_preprocess.py`)** | Move resize + normalize onto GPU | Slowed PCIe RTX 3090 (`8.19` vs `4.46 ms` due to H2D copy) | Enabled **only on Jetson/Tegra** UMA |
| **ModelOpt INT8 PTQ / QAD (`CrossKD + OSA`)** | Quantize `YOLO26s`/`26n` to INT8 for Ampere Tensor Cores | `2.42×` on `62.4G`-MAC `YOLO26x` (`10.45 -> 4.33 ms`), but **slower** than FP16 at `B=1` on `26s`/`26n` due to `39–209` Q/DQ Reformat nodes | Rejected for `B=1` `26n`/`26s`; Stage 2a Pose PTQ collapsed (`72.5% -> 21.5%`) |
| **DepGraph Isomorphic Pruning (`round_to=32`)** | Prune `-25%..-30%` MACs + `640` Mosaic + EMA + `26x` KD | `26s` pruned30 hit `78.91%` GT F1 (`1.06–1.10×` Graph); pruning `26n` dropped `-12%` GT R (capacity floor) | Rejected in favor of unpruned `26n` |
| **CUDA Graph Replay (`torch.cuda.CUDAGraph`)** | Eliminate `1.8–3.4 ms` WDDM / ARM CPU kernel-enqueue floor | Exposed `1.42–1.80×` true GPU speedups (`0.02–0.10 ms` enqueue) | Verified in `trtexec` / standalone runner |
| **`YOLO26x -> YOLO26n` Super-Teacher KD** | Distill `26x` (`CrossKD + OSA`) into dense FP16 `YOLO26n` | `-65%..-75%` MACs, `-55%..-67%` engine size, **beats `26s` accuracy** (distilling `26n-pose` from `26s` hurt: `76.19%` vs `83.33%`) | **Promoted for Stage 1 & Stage 2a** |

### 5.2 Cross-Hardware Latency & Accuracy (`384×640`, `batch=1` Pure GPU ms)

| Stage / Model Variant | Key Accuracy Metric | Engine Size (Orin / 3050) | RTX 3050 (Norm / Graph) | AGX Orin `50W` (Norm / Graph) |
| :---: | :---: | :---: | :---: | :---: |
| **S1** `26s` FP16 (`kdgtclean @0.20`) | GT F1 69.24% (89.58% R, 52 OOD); Lab 37.19% | 20.60 / 60.85 MB | 2.67 / 2.32 ms | 4.38 / 3.13 ms |
| **S1** `26s` INT8 PTQ `@0.22` | GT F1 71.22% (91.25% R, 24 OOD); Lab 37.26% | 12.96 / 26.43 MB | 4.38 / 2.61 ms | 5.23 / 3.65 ms |
| **S1** `26s` Pruned30 v2 FP16 `@0.20` | GT F1 **78.91%** (84.17% R, 7 OOD); Lab 40.10% | 16.05 / 57.81 MB | 3.50 / 2.10 ms | 4.18 / 2.95 ms |
| **S1 `26n kd26x` FP16 `@0.22` (BASELINE)** | GT F1 **74.91%** (84.58% R, 18 OOD); **Lab 40.84%** | **6.75 / 27.28 MB** | 2.84 / **1.32 ms** | 3.51 / **2.21 ms** |
| **S1** `26n` Pruned25 `kd26x` FP16 `@0.20` | GT F1 70.64% (72.92% R — capacity floor) | 6.03 / 27.25 MB | 2.65 / 1.18 ms | 3.37 / 2.09 ms |
| **S1** `26n kd26x` INT8 QAD `@0.20` | GT F1 73.98% (79.17% R); Lab 39.54% | 4.86 / 11.80 MB | 3.99 / 1.62 ms | 4.22 / 2.64 ms |
| **S2a** `26s-pose` FP16 | Val-72 F1 77.42% / All-145 72.51% / 4.88 px | 22.65 / 69.09 MB | 3.19 / 2.54 ms | 5.03 / 3.49 ms |
| **S2a** `26s-pose` INT8 PTQ | Val-72 **37.21%** / All-145 **21.49%** / 16.44 px | 14.99 / 34.47 MB | 4.30 / 2.74 ms | 5.87 / 3.99 ms |
| **S2a** `26s-pose` INT8 QAD | Val-72 81.36% / All-145 74.56% / 5.48 px | 14.95 / 34.16 MB | 4.17 / 2.67 ms | 5.87 / 3.97 ms |
| **S2a `26n-pose kd26x` FP16 (BASELINE)** | **Val-72 83.33%** / **All-145 74.12%** / 5.62 px | **8.05 / 34.11 MB** | 3.01 / **1.41 ms** | 3.96 / **2.40 ms** |
| **S2a** `26n-pose kd26x` INT8 QAD | Val-72 81.36% / All-145 73.37% / 5.84 px | 5.44 / 21.02 MB | 4.22 / 1.81 ms | 4.97 / 2.98 ms |
| **S2b** `pc3d_tier3` / `pc3d_dt3` / `stgcn` FP16 | 0.945–0.978 Window AUC (`relabel_v1`) | 1.43 / 1.44 / 6.17 MB | — | **0.81 / 0.80 / 1.40 ms** (Norm)<br>**0.70 / 0.69 / 0.84 ms** (Graph) |

### 5.3 Edge Deployment Hardware Target Analysis

| Target Device | Compute / Memory | Max JetPack / TRT | Est. or Measured `26n` Armed Budget | Deployment Verdict |
| :---: | :---: | :---: | :---: | :---: |
| **Jetson AGX Orin 64 GB (`MODE_50W`)** | Ampere `sm_87` (16 SMs) | JetPack 5.1.2 / TRT 8.5.2.2 | **5.31–6.84 ms** Graph (**146–188 FPS**) *(measured)* | Verified real-time headroom |
| **Jetson Orin Nano 8 GB (Super)** | Ampere `sm_87` (32 TCs, `102 GB/s`) | JetPack 6 / TRT `10.7–10.16` | **~9 ms** Stage 2a *(proxy est.)* | **Recommended minimum edge target** |
| **Original Jetson Nano 4 GB** | Maxwell `sm_53` (0.47 TFLOPS, `25.6 GB/s`) | JetPack 4.6 / TRT 8.2 (EOL) | ~35–70 ms Stage 2a (`~10–15 FPS` est.) | **Not sufficient** (compute + TRT `< 8.5` `one2one` parse fail + Python 3.6) |

*TRT Engineering Fixes:* Cast TRT keypoints to `np.float32` to eliminate `float16` `x.dot(x)` overflow in `normalize_skeleton_clip`, and exported static `M=1` `stgcn` via `onnxsim` (`0.000e+00` diff) for Jetson TRT 8.5.2 compatibility.

---

## 6. Repository Structure & Known Limitations

### Code & Documentation Map

| Path | Contents |
| :---: | :---: |
| `src/` | Production pipeline, Stage 1/2a/2b wrappers, per-track weapon gates, TRT builder, GPU letterbox |
| `models/` | `ST-GCN`, `CTR-GCN`, `PoseConv3D`, `SkateFormer`, and ensemble loader |
| `scripts/` | ONNX export, diagram generator, raw-video E2E benchmark, RTX 3050 & Jetson TRT benchmark scripts |
| `tests/` | Unit tests for Stage 2 blend, GPU letterbox, and worker guards |
| `weights/` | Weight & ONNX blueprint manifest (binaries excluded; see [`weights/README.md`](weights/README.md)) |
| `reports/` | Complete project history, methodology & audit ([`FINAL_PROJECT_SUMMARY.md`](reports/FINAL_PROJECT_SUMMARY.md)) |

### Known Limitations & Next Steps

| Area | Current Limitation | Planned Next Step |
| :---: | :--- | :--- |
| **Generalization (Actors, Rooms, Weapons)** | Evaluated on a single lab room, primary actor, and primary knife; unseen environments, actors, and weapon types are untested | Collect multi-room, multi-actor, and multi-weapon test clips (plus hard negatives) to quantify domain shift and guide fine-tuning / per-site calibration |
| **Knife-in-Hand Normal FA** | `1.07–1.56 FA/min` emitted by Stage 2b when a real knife is visibly held and moving during normal gestures | Mine hard-negative knife-handling clips and add multi-window temporal confirmation |
| **Edge Runtime & Security Port** | CUDA Graph speedups were measured via `trtexec` / standalone runner (`src/` still calls Ultralytics `AutoBackend`); live E2E on AGX Orin / physical Orin Nano and production security hardening (RTSP failover, watchdog, TLS alerting) are not yet implemented | Wire native TensorRT + CUDA Graph directly into `src/`, benchmark full E2E on Jetson hardware, and package as a hardened edge service (Docker/systemd watchdog, RTSP auto-reconnect, encrypted alerts) |
| **Historical Stability** | One unresolved fail-fast native crash (`0xC0000409`) occurred in 1 of 12 earlier `sim3` runs (0/8 live runs; non-reproducible in 3 reruns) | Run multi-hour soak tests under the native TensorRT runtime with crash-dump capture |

---

### Publication Status & License

- **Preprint in Preparation:** A full technical paper documenting the architecture, ablations, negative results, and 34-model Ampere edge compression benchmark is currently being prepared for preprint release (arXiv / IEEE TechRxiv). Citation details will be posted here once live.
- **License:** Copyright © 2026 Doan Phu Nguyen — **All Rights Reserved (Evaluation and Review Only)** while the manuscript is in preparation. Viewing and evaluating this repository for hiring or academic review is welcome; redistribution or reuse in other projects or publications requires written permission (see [`LICENSE`](LICENSE)).
