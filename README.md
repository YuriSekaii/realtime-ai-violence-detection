# Real-Time AI Violence Detection System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-orange.svg)](https://pytorch.org/)
[![YOLO26](https://img.shields.io/badge/YOLO-26n%20Distilled-green.svg)](https://docs.ultralytics.com/)
[![TensorRT FP16](https://img.shields.io/badge/TensorRT-FP16%20384x640-76B900.svg)](https://developer.nvidia.com/tensorrt)
[![ONNX](https://img.shields.io/badge/ONNX-Opset%2017-005CED.svg)](https://onnx.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A real-time, three-stage computer-vision pipeline (designed for edge GPU deployment) that detects violent attacks from live video streams (validated on bladed-weapon threats) using **YOLO26x-distilled YOLO26n** weapon & pose models, **per-track spatiotemporal weapon plausibility gating**, and a **3-model `PoseConv3D + ST-GCN` action ensemble (`relabel_v1`)** running in **TensorRT FP16 (`384×640`)**.

---

## Architecture

Instead of running heavy action recognition on every frame, the pipeline stays idle at **3 FPS** until a moving weapon is confirmed near a tracked person's hand, then runs **30 FPS** pose extraction over a TurboJPEG ring buffer (~188.5 MB for 1,200 1080p frames, `-97.5%` RAM).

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

---

## End-to-End Raw-Video Benchmark (`relabel_v1`, TensorRT FP16)

Evaluated via `scripts/bench_full_pipeline_e2e.py` on 24 held-out raw `.avi` recordings (`1920×1440` / `2560×1440` @ 30 FPS deterministic virtual clock, `Δ = 30` frames / `1.0 s` event-catch tolerance):

| Split | Takes (Duration) | Events | Caught (`Δ=30`) | Missed (`S1 / Static / Hand / S2b`) | False-Alarm Episodes (`FA/min`) |
|---|---|---:|---:|---|---:|
| **`test14`** (held-out attacks + mixed normal) | 12 (14.40 min) | 142 | **140 / 142 (98.6%)** | `0 / 0 / 0 / 2` | 10 (`1.07`) |
| **`test31`** (`002_checkerboard`) | 1 (3.62 min) | 42 | **40 / 42 (95.2%)** | `0 / 0 / 0 / 2` | 3 (`1.56`) |
| **`test_confuser`** (phone, pen, wallet, remote strikes) | 10 (6.99 min) | 0 | — | **22/22 (100%) S1 hits blocked** | **0 / 10 takes (`0.00`)** |
| **`042_put_down_table`** (gate stress test) | 1 (1.89 min) | 0 | — | 10/10 off-hand/no-person clips dropped | **0 (`0.00`)** |

- **Zero upstream gate misses:** `180 / 184` events caught end-to-end; all 4 misses reached Stage 2b and scored below `normal_q99`.
- **Stage 2b PyTorch vs. TensorRT FP16 parity:** Window AUC **0.9447** (`test14`), **0.9641** (`test31`), **0.9782** (`test_confuser`), max `|PT - TRT|` probability difference `<= 0.000691`, `3.83–3.84 ms`/clip vs `10.85–10.93 ms` PyTorch on RTX 3090.

---

## GPU Latency & Model Compression Findings

Benchmarked across **31 TensorRT 11.4 engines on RTX 3050 (6 GB)** and **34 TensorRT 8.5.2.2 engines on Jetson AGX Orin 64 GB (`MODE_50W`)** at `384×640`, `batch=1`:

| Stage & Model | Key Accuracy Metric | Engine Size (Orin / 3050) | RTX 3050 (Norm / CUDA Graph) | AGX Orin `50W` (Norm / CUDA Graph) |
|---|---|---:|---:|---:|
| **S1 `YOLO26n kd26x` FP16 (Baseline)** | **74.91%** GT F1 (`18` OOD FP), **40.84%** Lab Mean | **6.75 / 27.28 MB** | 2.84 / **1.32 ms** | 3.51 / **2.21 ms** |
| **S1** `YOLO26s` FP16 / INT8 PTQ | 69.24% / 71.22% GT F1 (`52` / `24` OOD FP) | 20.60 / 60.85 MB | 2.67–4.38 / 2.32–2.61 ms | 4.38–5.23 / 3.13–3.65 ms |
| **S2a `YOLO26n-pose kd26x` FP16 (Baseline)** | **83.33%** Val-72 F1 (+5.91% vs `26s`), `5.62 px` drift | **8.05 / 34.11 MB** | 3.01 / **1.41 ms** | 3.96 / **2.40 ms** |
| **S2a** `YOLO26s-pose` FP16 / INT8 QAD | 77.42% / 81.36% Val-72 F1 (`PTQ` collapsed to 37.21%) | 22.65 / 69.09 MB | 3.19–4.17 / 2.54–2.67 ms | 5.03–5.87 / 3.49–3.97 ms |
| **S2b** `relabel_v1` FP16 (`pc3d_t3 / dt3 / stgcn`) | 0.945–0.978 Window AUC | 1.43 / 1.44 / 6.17 MB (Orin) | — | **0.81 / 0.80 / 1.40 ms** (Norm)<br>**0.70 / 0.69 / 0.84 ms** (Graph) |

- **Combined 3-Stage Pure-GPU Budget on Jetson AGX Orin `MODE_50W`:** **`5.31–6.84 ms` with CUDA Graphs (`146–188 FPS`)** or **`8.28–10.48 ms` normal (`95–121 FPS`)**.
- **Why `YOLO26n kd26x FP16` beat INT8 & Pruning:** Although INT8 QAD achieved a verified `2.42×` speedup on compute-bound `YOLO26x`, at `batch=1` `384×640` on `YOLO26s`/`26n` the extra Q/DQ Reformat nodes (`+39` to `+150` layers) ran slower than FP16, while pruning `YOLO26n` hit a capacity floor (`-12%` recall). Distilling `YOLO26x -> YOLO26n` (CrossKD + OSA) cut MACs by `65–75%` and engine sizes by `55–67%` in a clean dense FP16 graph.

---

## Key Engineering Highlights

- **Ultralytics `8.4.6` vs `8.4.9` Optimizer Regression:** Diagnosed a silent default optimizer switch (`MuSGD lr=0.002` -> `AdamW` / `MuSGD lr=0.01`) that dropped Stage 1 recall by ~25 points; pinning `MuSGD(lr=0.002)` restored exact reproducibility.
- **KD `one2one` Duplicate-Box Bug:** Discovered that distilling YOLO26's `one2one` head broke NMS-free suppression (`127–167` duplicate boxes on matched knives); adding `nms_iou=0.50` jumped `kdgtNL` recall from `79.1%` to **`85.0%` at `>=90%` precision**.
- **CUDA Graph Enqueue Floor Discovery:** Identified ~`2.5 ms` Windows WDDM and `1.8–3.4 ms` Jetson ARM CPU enqueue floors masking lightweight models; CUDA Graph replay exposed `1.42–1.80×` true GPU speedups.
- **Frame-Exact Stage 2 Relabeling (`relabel_v1`):** Replaced coarse 1.7 s speed-peak cuts with AI + cross-check audited `[clear_start, violent_end]` intervals across 358 real items (`853` violent events), eliminating camera-shortcut artifacts and raising Window AUC from `0.71` to `0.945–0.964`.
- **Pipeline Hardening:** Fixed double-normalization heatmap collapse (`6 -> 19` body cells), TensorRT `float16` `x.dot(x)` keypoint overflow, `stgcn` static `M=1` ONNX export for TRT 8.5.2, and BoT-SORT -> ByteTrack (`34.0 -> 11.5 ms`/frame, `0` dropped frames).

---

## Quick Start

### 1. Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-tensorrt.txt   # or requirements.txt for PyTorch-only
```
Place the baseline weights/blueprints in `weights/` (see [`weights/README.md`](weights/README.md)).

### 2. Run Live Camera Inference or Dry-Run
```powershell
# Windows one-click launchers (auto-compiles TensorRT engines from ONNX on first run)
run_webcam_tensorrt.bat
run_webcam_pytorch.bat

# CLI synthetic dry-run verification
python src/inference_production_pipeline.py --dry-run --backend tensorrt
```

### 3. Run Unit Tests
```powershell
python tests/test_stage2_blend.py
python tests/test_gpu_preprocess.py
python tests/test_worker_guard.py
```

---

## Repository Layout

```
├── src/                # Production pipeline, Stage 1/2a/2b wrappers, weapon gates, TRT builder
├── models/             # ST-GCN, CTR-GCN, PoseConv3D, SkateFormer, and ensemble loader
├── scripts/            # ONNX export, raw-video E2E benchmark, RTX 3050 & Jetson TRT benchmarks
├── tests/              # Unit tests for Stage 2 blend, GPU letterbox, and worker guards
├── weights/            # Weight/blueprint manifest (binaries excluded from Git)
├── reports/            # Full technical summary (FINAL_PROJECT_SUMMARY.md)
├── run_webcam_*.bat    # Windows TensorRT and PyTorch webcam launchers
└── requirements*.txt   # Core and TensorRT Python dependencies
```

---

## Known Limitations

- **Single actor / single room:** Held-out `test14` and `test31` recordings share the lab environment and primary actor; multi-person / multi-room generalization is not yet measured.
- **Knife-in-hand normal motion (`1.07–1.56 FA/min`):** When a real knife is visibly held and moving during non-attack gestures, Stage 2b still emits ~1–1.5 false-alarm episodes per minute.
- **Production CUDA Graphs & full standalone edge-camera deployment:** Measured via `trtexec` / standalone CUDA Graph runner; `src/` still calls Ultralytics `AutoBackend` without CUDA Graphs enabled in the live loop, and full live E2E deployment on standalone edge security camera hardware (Jetson Orin) is planned next.

For full methodology, ablation tables, and experiment provenance across all 198 development commits, see [`reports/FINAL_PROJECT_SUMMARY.md`](reports/FINAL_PROJECT_SUMMARY.md).
