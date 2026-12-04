# Real-Time AI Violence Detection System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-orange.svg)](https://pytorch.org/)
[![YOLO26](https://img.shields.io/badge/YOLO-26n%20Distilled-green.svg)](https://docs.ultralytics.com/)
[![TensorRT FP16](https://img.shields.io/badge/TensorRT-FP16%20384x640-76B900.svg)](https://developer.nvidia.com/tensorrt)
[![ONNX](https://img.shields.io/badge/ONNX-Opset%2017-005CED.svg)](https://onnx.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A real-time, three-stage computer-vision pipeline (designed for edge GPU deployment) that detects violent assaults from live camera streams (validated on bladed-weapon threats) using **YOLO26x-distilled YOLO26n** weapon & pose models, **per-track spatiotemporal weapon plausibility gating**, and a **3-model `PoseConv3D + ST-GCN` action ensemble (`relabel_v1`)** running in **TensorRT FP16 (`384×640`)**.

> **Project Scope Note:** This repository is a clean code, architecture, and benchmark showcase distilled from an 11-month R&D project (Jan–Dec 2026, 198 development commits; full technical report in [`reports/FINAL_PROJECT_SUMMARY.md`](reports/FINAL_PROJECT_SUMMARY.md)). Private lab recordings, datasets, and trained weight binaries are intentionally omitted. The system is evaluated in a controlled lab setting and has **not** yet been tested across unseen rooms, actors, or different weapon types.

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

| Component | Baseline Model / Configuration | Key Accuracy / Quality Result | GPU Speed / Footprint |
|---|---|---|---|
| **Stage 1** (`3 FPS` scan) | `stage1_yolo26n_kd26x_fp16` (`conf=0.22`, `nms_iou=0.50`, `384×640`) | **74.91%** GT F1 (`84.58%` R, `18` OOD FP vs `26s` `69.24%` / `52`); **40.84%** Lab Knife Mean (highest tested); Phone FA **1.80%** | **1.32 ms** Graph (`2.84 ms` Norm) on RTX 3050; **2.21 ms** Graph (`3.51 ms` Norm, `6.75 MB`) on AGX Orin |
| **Weapon Gates** | Per-track 3-hit `WeaponMotionGate` (`min_move=0.15`, `max_move=6.0`, `arm_hits=3`) + `weapon_in_hand` (`<= 0.5` torso) | Blocks **22/22 (100%)** non-weapon confuser hits (`0/10` phone/pen/wallet/remote takes alarmed); **0** false drops on held-knife clips | Negligible CPU overhead (`< 0.1 ms`) |
| **Stage 2a** (`30 FPS` armed) | `yolo26n-pose_kd26x_fp16` + ByteTrack (`50`-frame window, `stride=10`) | Downstream Val-72 F1 **83.33%** (`+5.91%` vs `26s-pose`), All-145 F1 **74.12%**, `5.62 px` drift vs `26x-pose` oracle | **1.41 ms** Graph (`3.01 ms` Norm) on RTX 3050; **2.40 ms** Graph (`3.96 ms` Norm, `8.05 MB`) on AGX Orin |
| **Stage 2b** (Action Ensemble) | `relabel_v1` 3-model output blend (`poseconv3d_tier3` + `poseconv3d_dt3` + `stgcn`, `normal_q99 = 2.3663`) | Window AUC **0.9447** (`test14`), **0.9641** (`test31`), **0.9782** (`test_confuser`); max `\|PT - TRT\| <= 0.000691` | **3.83–3.84 ms**/clip on RTX 3090; **0.70–2.23 ms** Graph on AGX Orin |
| **Full Raw-Video E2E** | Complete 3-stage TensorRT FP16 replay (24 held-out `.avi` takes, `Δ=30` frames / `1.0 s`) | **`test14` 140/142 (98.6%)**, **`test31` 40/42 (95.2%)**, **`test_confuser` 0/10 takes (`0.00 FA/min`)**, `0` upstream gate misses | Combined 3-stage pure-GPU on AGX Orin `MODE_50W`: **5.31–6.84 ms** Graph (**146–188 FPS**) / **8.28–10.48 ms** Norm (**95–121 FPS**) |

---

## 1. System Architecture & Pipeline Engineering

Running continuous pose estimation and 3D action recognition on every high-resolution frame exhausts edge GPUs. This pipeline decouples detection into a **hierarchical gated architecture**:

```mermaid
flowchart LR
    A["30 FPS Camera Stream"] --> B["TurboJPEG Ring Buffer<br/>(1,200 frames, ~188 MB)"]
    B --> C["Stage 1 (3 FPS Scan)<br/>YOLO26n kd26x FP16<br/>conf=0.22, nms_iou=0.50"]
    C --> D["Per-Track 3-Hit WeaponMotionGate<br/>min_move=0.15, max_move=6.0, arm_hits=3"]
    D -->|Armed| E["Stage 2a (30 FPS)<br/>YOLO26n-pose kd26x FP16 + ByteTrack<br/>50-frame window, stride=10"]
    E --> F["Hand Gate<br/>weapon_in_hand <= 0.5 torso"]
    F -->|In Hand| G["Stage 2b (relabel_v1 TRT FP16)<br/>PoseConv3D T3 + DT3 + ST-GCN<br/>Output Blend @ normal_q99"]
    G -->|Score >= 2.3663| H["Violence / Threat Alarm"]
```

### Key Systems Optimizations
- **In-Memory TurboJPEG Ring Buffer (`src/pipeline_buffer.py`):** Storing 1,200 raw `1080p` NumPy frames consumed `7,464 MB` (`1,055 MB` at `480p`). SIMD JPEG compression (`Q=85`, `+0.88 ms` ingest) reduced memory to **~188.5 MB (`-97.5%`, `39.6×` compression)** with `1.00000` cosine similarity on extracted embeddings.
- **80%-Overlap Pose Caching & Cold-Start Catch-Up (`src/stage2a_pose_tracker.py`):** Advancing a 50-frame window by `stride=10` reuses 40 cached skeletons (`FrameItem.skeleton`) and runs pose only on 10 new frames. When cold-starting with backlog `> 15` frames, strided pose extraction + linear interpolation eliminates frame drops (`163 -> 0` skipped frames, backlog `25/73 -> 0/5` frames).
- **ByteTrack Threat-Actor Locking:** Replaced Ultralytics default BoT-SORT with ByteTrack (`34.0 -> 11.5 ms`/frame in-pipeline; `15 -> 0` multi-person ID swaps).
- **Live Camera & UI Latency Fixes:** Fixed Windows `timeBeginPeriod(1)` (`waitKey` `15.02 -> 1.64 ms`) + ROI blending (`3.77 -> 0.03 ms`), doubling OpenCV display throughput from `15.1 -> 30 FPS`, and reduced camera discovery / hot-swap freezes from `10–12 s / 3.5 s` to `0.14 s / 0 s`.
- **Two-Layer Weapon Plausibility Gates (`src/weapon_gate.py`):**
  1. *Static / Motion Gate (`WeaponMotionGate`):* Compares detections per object track within `1.5 s` (`max_move=6.0`, `dt_scale` clamped `1.0–2.0`). Requires `arm_hits=3` moving sightings (`>= 0.15` box diagonals) to arm Stage 2a; `3` consecutive stationary sightings mark an object `static` and ignore it.
  2. *Hand Gate (`weapon_in_hand`):* Measures minimum wrist-to-weapon-box distance normalized by torso length (`<= 0.5` required; drops `far` and `no_person` clips before Stage 2b, while allowing `unknown` when wrists are occluded by motion blur).

---

## 2. End-to-End Raw-Video Benchmark (`relabel_v1`, TensorRT FP16)

Evaluated via [`scripts/bench_full_pipeline_e2e.py`](scripts/bench_full_pipeline_e2e.py) on 24 held-out raw `.avi` takes (`1920×1440` / `2560×1440` @ 30 FPS deterministic virtual clock, `384×640` TensorRT FP16):

| Split | Gate Version | S1 Dets | Discarded Before 2a | Armed Ep | Clips -> 2a | Hand Gate Drops | Ev Caught (`Δ=30` / `1.0 s`) | FD Clips / Ep (`FA/min`) |
|---|---|---:|---|---:|---:|---:|---|---:|
| `test14` (12 takes, 14.40m) | Flat 2-hit (`v1`) | 988 | 45 | 21 | 1,533 | 0 | 140/142 (98.6%) | 37 / 9 (0.96) |
| `test14` (12 takes, 14.40m) | **Track 3-hit (`v2`)** | 988 | **60** | 20 | 1,498 | **0** | **140/142 (98.6%)** | 36 / 10 (**1.07**) |
| `test31` (1 take, 3.62m) | Flat 2-hit (`v1`) | 476 | 14 | 1 | 648 | 0 | 40/42 (95.2%) | 12 / 3 (1.56) |
| `test31` (1 take, 3.62m) | **Track 3-hit (`v2`)** | 476 | 12 | 1 | 648 | **0** | **40/42 (95.2%)** | 12 / 3 (**1.56**) |
| `test_confuser` (10 takes, 6.99m) | Flat 2-hit (`v1`) | 22 | 16 (72.7%) | 4 | 45 | 0 | — | 27 / 3 (0.43, 8/10 clean) |
| `test_confuser` (10 takes, 6.99m) | **Track 3-hit (`v2`)** | 22 | **22 (100%)** | **0** | **0** | — | — | **0 / 0 (0.00, 10/10 clean)** |
| `042_put_down_table` *(stress)* | **Track 3-hit (`v2`)** | 114 | **34** (vs 19 `v1`) | **9** | **197** | **10** (`5 far / 5 no_person`) | — | **0 / 0 (0.00)** |

- **Zero upstream misses:** All `184` violent events (`142` on `test14`, `42` on `test31`) passed Stage 1, Static Gate, and Hand Gate (`0` blocked); only `4` subtle events scored below `normal_q99` in Stage 2b.
- **Tolerance sensitivity (`v1`):** `Δ = 15` (`0.5 s`): `139/142 (97.9%)` on `test14`, `40/42 (95.2%)` on `test31`; `Δ = 0` (exact overlap): `133/142 (93.7%)` and `40/42 (95.2%)`.
- **RTX 3090 E2E TensorRT latencies (median / p95):** Stage 1 `8.38–14.51 / 11.34–19.59 ms/scan`, Stage 2a `8.48–10.10 / 12.91–16.59 ms/frame`, Stage 2b `10.90–13.83 / 15.42–21.79 ms/clip`.

---

## 3. Stage 1 Research & Breakthroughs (Weapon Detection)

### 3.1 Architecture & Paradigm Ablations (715-Image Ground Truth, IoU 0.20)
To test whether foundation models, open-vocabulary detectors, or depth/HOI guards could suppress clothing-seam and fist false positives, five alternatives were benchmarked against `YOLO26s` on RTX 3090:

| Version | Method | F1 | Precision | Recall | False Alarms | Latency (RTX 3090) | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| v4.00 | `YOLO26s` (`@0.45`, `640×640`) | **86.9%** | **89.8%** | 84.2% | **23** | **12.9 ms** | **Kept** |
| v4.10 | `Sa2VA-7B` MLLM + SAM-2 *(~75 imgs)* | 35.3% | 54.5% | 26.1% | 5 | 1,911 ms (`16 GB` VRAM) | Rejected (148× slower) |
| v4.20 | `Grounding DINO 1.5` | 30.5% | 31.6% | 29.6% | 154 | 186 ms | Rejected (domain gap) |
| v4.30 | `+ DINOv2` Hand-Contact Guard | 84.1% | 82.4% | 85.8% | 44 (`-84%` OOD) | 33.9 ms | Optional research guard |
| v4.40 | `+ Monocular Depth Filter` | 86.1% | 83.3% | **89.2%** | 43 | 113 ms | Rejected (too slow) |
| v4.50 | Greedy NMS instead of NMS-free | 82.3% | 79.5% | 85.4% | 53 (`+130%`) | 12.5 ms | NMS-free confirmed |

- **23 Failed P2-Head Attempts (`0.05–0.81` F1):** Diagnosed a `reg_max` `1` vs `16` mismatch when transplanting weights into YOLO26's DFL-free `one2one` head; adding P2 also expanded head grid cells `4.05×` (`5,040 -> 20,400` at `384×640`).
- **Engineering bug fixed during evaluation:** `Sa2VA-7B` initially ran on random weights because `base_model_prefix` silently skipped all `1,632` weight tensors under `strict=False` until remapped.

### 3.2 Real-Camera Root Causes & Label Audits (Nov 13–26)
Moving from the original 715-image test set to the lab camera exposed six hidden root causes:
1. **Phone Confuser Recall Collapse (`74.2% -> 37.5%`):** Shipped `yolo_weapon_distilled.pt` flagged handheld phones on `19–61%` of frames. Training with phones as background negatives collapsed recall because YOLO26 uses unmodulated BCE + STAL `one2one` assignment; adding an explicit 3rd `phone` class resolved it.
2. **`384×640` vs `640×640` Scale Artifact (`76.4%` vs `86.9%`):** Sweeping input sizes on `2560×1600` images proved every `0.25×` shrink factor (`400×640`, `416×640`, `480×640`, `640×640`) hit `86.1–86.9%` F1, whereas `0.24×` (`384×640`) dropped to `76.4%` — the model had memorized the exact `0.25×` scale of the original training set.
3. **Unused Teacher & Ultralytics `8.4.6` vs `8.4.9` Optimizer Regression:** Original `train_yolo_distill.py` froze `YOLO26x` but never used it in the loss. Worse, `ultralytics 8.4.9` silently switched `optimizer=auto` from `MuSGD(lr=0.002)` to `AdamW` (<10k iters) / `MuSGD(lr=0.01)` (>10k iters, `5×` lr), dropping every retrain by ~25 pts recall. Pinning `8.4.6` + `MuSGD(lr=0.002)` reproduced shipped `results.csv` to 5 decimals across all 127 epochs.
4. **Incomplete Ground Truth (`Ground_Truth_Dataset_v2`):** The original 715-image test set had been auto-labeled at `0.40` conf, missing `102` knives (`240 -> 342` boxes; shipped true recall @0.45 was `56.7%`, not `74.2%`), and original training missed `80` knives (`450 -> 530`).
5. **Critical KD `one2one` Duplicate-Box Bug (Nov 20):** Distilling YOLO26's `one2one` head broke single-box suppression, producing `127–167` duplicate boxes on already-matched knives (counted as FPs). Adding `nms_iou=0.50` jumped `kdgtNL` from `79.1%` to **`85.0%` recall at `90.3%` precision**.
6. **Multi-Stage Lab Label & Training Audits:** Built `lab_stage1_gt` (`9,055` tiles, 3-voter Haiku + Opus + human review; caught `730` white-cart shadow FPs), split `1,437` test knives by visibility (`925` clear, `209` blurred, `294` hidden), and ran a hybrid **2-fold take-grouped OOF + Detect-head TracIn + P3/P4 RoI k-NN** audit (`81.2%` triage reduction) to produce `lab_gt_clean` (`4,395` train, `350` val; fixed 77 frame corruptions and reassigned 41 mislabelled phone boxes).

| Stage 1 Model (`384×640`, NMS `0.50` on retrained) | Lab Clear R (/925) | Lab All R (/1,437) | Lab All P | Lab Fast-Hand P | GTv2 P / R | Orig GT (715 imgs) P / R / F1 |
|---|---|---|---|---|---|---|
| Shipped `yolo_weapon_distilled` (@0.20) | 84.1% | — | 66.2% | 91.1% | 80.3 / 65.5 (@0.25) | 69.6 / 83.8 (@0.25) |
| `kdgtNL` KD `YOLO26s` (@0.20) | 91.9% | 83.0% | **95.7%** | **95.8%** | 85.6 / 76.6 | — |
| `kdgtclean` KD `YOLO26s` (@0.20) | **92.4%** | **84.7%** | 94.9% | **95.8%** | 78.2 / 81.6 | 56.43 / **89.58** / 69.24 (TRT) |
| **`stage1_yolo26n_kd26x_fp16` (@0.22, FINAL)** | — | **40.84% Lab Mean** (`1.80%` Ph050) | — | — | — | **67.22 / 84.58 / 74.91** (`18` OOD FP) |

---

## 4. Stage 2 Research & Breakthroughs (Action Recognition)

### 4.1 Backbone, OOD Gating & Cascade Evolution (Sep)
Fourteen incremental versions (`v1.00–v3.10`) and Phase 2 cascade optimization systematically solved memory, distance invariance, tracking, OOD gating, and latency on the initial 148-clip validation split:
- **Torso-Scale Normalization (`L_torso`):** Replaced centroid subtraction with shoulder-to-hip distance scaling, cutting missed attacks from `8 -> 2` (`24.2% -> 6.1%`).
- **OOD Manifold Gating:** Progressed through Euclidean k-NN (`0.765` F1) -> Cosine k-NN (`0.774`) -> ViM (`0.805`) -> ASH-B (`0.789`) -> **Relative Mahalanobis Distance (RMD, `0.917` F1, `0/33` missed)**.
- **Backbone & Cross-Paradigm KD:** Evaluated `ST-GCN` (`3.01M`, `0.917`), `CTR-GCN` (`1.33M`, `0.901`), `SkateFormer` (`447k`, `0.788` — overfit small data), `Skeleton-OOD` (`0.713`), and downscaled `PoseConv3D` (`3.55M` `0.841` -> **Tier 3 `598k` `0.886`** -> Tier 5 `132k` `0.862`, `0` FP). Distilling `ST-GCN -> PoseConv3D Tier 3` via Relational KD (RKD) achieved `100%` recall on winter-coat concealed attacks (`16/16`).
- **Staircase Cascade (`v5.10`):** Sequencing `pc3d_tier3 -> pc3d_dt3 -> stgcn` allowed zero-copy 3D heatmap reuse (`-2.53 ms / -30.3%` Tier 2 latency) and early exit for `77.9%` of clips (`34.8 FPS`, `3.07 ms` median latency).

### 4.2 Post-Mortem of the `1.000` F1 Artifact & Real-Camera Gap (Oct–Nov)
On the live lab camera, the initial Stage 2 cascade caught **0/23** live attacks and **1/31** on Take 002 (per-tier AUC `0.55 / 0.74 / 0.49`). Diagnosis uncovered five root causes:
1. **Cut-Down-only loader bug:** The validation suite only read the first subfolder (`Cut-Down`), skipping `39` Thrust and `32` Stab clips (full live-style score was Thrust `16/39`, Stab `26/32`, Cut-Down `29/33`).
2. **Test-set threshold tuning & cross-camera bias:** `19,359` threshold combinations were tuned on the same 77 videos, while normal clips were `360×640` internet videos and attacks were `2560×1600` lab clips.
3. **Double-normalization heatmap bug:** Coordinates were normalized twice, shrinking bodies from `19` to `6` cells (fixed to `~3e-6` diff).
4. **`rmd_reference` all-window bug:** Computing the RMD background Gaussian across *all* windows (72% attacks) cancelled distances and pushed RMD AUC to `0.25–0.37` until restricted to normal-only windows (`0.767–0.782`).
5. **Lack of real lab normal motions:** `sim3` (corrected 3D skeleton simulator) reached `15.3/31` at `0` FA on Take 002 but `0–2%` on `Validate`; 8-direction OpenSim re-filming of the original dataset actually hurt Take 002 AUC (`0.413 -> 0.363 -> 0.330`), proving the training code was bug-free (`0.987–1.000` self-test F1) and **real lab normal recordings** were the missing piece (`0.611 -> 0.813` AUC once Nov 14 `train_normal` takes were added).

### 4.3 Frame-Exact Relabeling & `relabel_v1` Promotion (Dec 4)
Relabeled all **358 real items** (`271` short clips + `87` lab takes) using 100% AI eye inspection + Pass-2 model cross-check across `14,712` windows (`594` flags audited with RGB + 17-joint skeleton + wrist-speed tables -> `21` additions, `63` boundary fixes, `135` removals), defining **853 violent events + 76 normal-only items** with exact `[clear_start, violent_end]` 50-frame overlap (no `GUARD` blindspot). Retraining the 3-model recipe on `14,559` strictly training windows produced **`relabel_v1`** (TensorRT FP16 max `|PT - TRT| <= 0.000691`, `3.83–3.84 ms`/clip vs `10.85–10.93 ms` PyTorch on RTX 3090):

| Model | Split | Window AUC | `normal_q99` P / R / F1 | `normal_q99` Ev Caught / FA | `best_f1_cal` P / R / F1 (`preFP / postFP`) |
|---|---|---|---|---|---|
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

Conducted a 12-phase optimization study across RTX 3090 (incl. `batch=10` Orin Nano compute-saturation proxy), **Edge PC RTX 3050 6 GB (TRT 11.4, 31 engines)**, and **Jetson AGX Orin 64 GB `MODE_50W` (JetPack 5.1.2 / TRT 8.5.2.2, 34 engines)** at `384×640`, `batch=1`:

### Key Empirical Findings
1. **GPU letterbox only helps unified memory:** On discrete PCIe GPUs (RTX 3090), full-frame H2D copy slowed Stage 1 (`8.19 ms` GPU vs `4.46 ms` CPU); auto-enabled only on Jetson/Tegra.
2. **INT8 Q/DQ is slower than FP16 on lightweight `B=1` models:** Compute-bound INT8 scaling was verified on `62.4G`-MAC `YOLO26x` (`10.45 -> 4.33 ms`, **`2.42×`**), and matched `640` Mosaic + `384` close + EMA + `YOLO26x` teacher cured v1 recall loss (`pruned30_v2` FP16 reached `78.91%` GT F1; `int8qad_v2` reached `91.67%` GT R). However, on `YOLO26s` and `YOLO26n`, adding `39–209` Q/DQ Reformat nodes cost more GPU time than INT8 Tensor Cores saved (`0.86–0.97×` on `26s`, `~20–26%` slower than `26n` FP16 on RTX 3050 and AGX Orin).
3. **Stage 2a Pose INT8 PTQ collapses downstream action recognition:** `yolo26s-pose_int8ptq` drifted `16.44 px` vs `26x-pose` and dropped Stage 2b Validate-145 F1 from `72.51% -> 21.49%` (rescued only by QAD).
4. **CUDA Graph discovery:** Windows WDDM (`~2.5 ms`) and Jetson ARM (`1.82–3.37 ms`) CPU enqueue floors masked lightweight model gains under normal `execute_async_v3`; CUDA Graphs dropped enqueue to `0.02–0.10 ms` and exposed `1.42–1.80×` GPU speedups.
5. **Why `YOLO26n kd26x FP16` won promotion for Stage 1 & Stage 2a:** Cuts MACs `-74.5%` (S1) / `-64.8%` (S2a) and engine size `-55%` to `-67%` in a clean dense FP16 graph while beating `YOLO26s` on accuracy via `YOLO26x` CrossKD/OSA distillation (distilling `26n-pose` from `26s` hurt accuracy `76.19%` vs `83.33%` from `26x`; pruning `26n` another `-25%` hit a capacity floor).

### Cross-Hardware Latency & Accuracy (`384×640`, `batch=1` Pure GPU ms)

| Stage / Model Variant | Key Accuracy Metric | Engine Size (Orin / 3050) | RTX 3050 (Norm / Graph) | AGX Orin `50W` (Norm / Graph) |
|---|---|---:|---:|---:|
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
| **S2b** `pc3d_tier3` / `pc3d_dt3` / `stgcn` FP16 | 0.945–0.978 Window AUC (`relabel_v1`) | 1.43 / 1.44 / 6.17 MB (Orin) | — | **0.81 / 0.80 / 1.40 ms** (Norm)<br>**0.70 / 0.69 / 0.84 ms** (Graph) |

- **Combined 3-Stage Pure-GPU Budget on Jetson AGX Orin `MODE_50W`:** **`5.31–6.84 ms` CUDA Graph (`146–188 FPS`)** / **`8.28–10.48 ms` normal (`95–121 FPS`)**.
- **Edge Hardware Analysis:** **Jetson Orin Nano 8 GB (Super)** (`~9 ms` proxy-estimated Stage 2a, JetPack 6 / TRT 10) is the practical minimum target. **Original Jetson Nano 4 GB (Maxwell, `sm_53`, TRT 8.2)** is blocked by armed-mode 30 FPS compute, 4 GB RAM, and TRT `< 8.5` inability to parse YOLO26's `one2one` head.
- **TRT Engineering Fixes:** Cast TRT keypoints to `np.float32` to eliminate `float16` `x.dot(x)` overflow in `normalize_skeleton_clip`, and exported static `M=1` `stgcn` via `onnxsim` (`0.000e+00` diff) for Jetson TRT 8.5.2 compatibility.

---

## 6. Repository Structure & Known Limitations

### Code & Documentation Map
```
├── src/                # Production pipeline, Stage 1/2a/2b wrappers, weapon gates, TRT builder, GPU preproc
├── models/             # ST-GCN, CTR-GCN, PoseConv3D, SkateFormer, and ensemble loader
├── scripts/            # ONNX export, raw-video E2E benchmark, RTX 3050 & Jetson TRT benchmark scripts
├── tests/              # Unit tests for Stage 2 blend, GPU letterbox, and worker guards
├── weights/            # Weight & ONNX blueprint manifest (binaries excluded; see weights/README.md)
├── reports/            # Complete project history, methodology & audit (FINAL_PROJECT_SUMMARY.md)
├── run_webcam_*.bat    # Windows TensorRT and PyTorch launchers
└── requirements*.txt   # Core and TensorRT Python dependencies
```

### Known Limitations & Unchecked Areas
- **Single actor, single room, single primary weapon:** Held-out `test14` and `test31` recordings were captured in the same lab room with the same primary actor and knife; generalization to new environments, actors, and unseen knife geometries is untested.
- **Knife-in-hand normal false alarms (`1.07–1.56 FA/min`):** When a real knife is visibly held and moving during non-attack motions, Stage 2b still emits ~1–1.5 false-alarm episodes per minute.
- **Standalone edge-camera deployment:** CUDA Graph speedups (`1.32–2.40 ms`) were measured via `trtexec` / standalone CUDA Graph profiling (`src/` still calls Ultralytics `AutoBackend`); live multi-threaded E2E on RTX 3050 / Jetson AGX Orin and physical Jetson Orin Nano hardware were not timed.
- **One-off historical crash:** An unresolved fail-fast native crash (`0xC0000409`) occurred once in 12 earlier `sim3` pipeline runs on the dev PC (0/8 live runs; did not reproduce in 3 reruns).
