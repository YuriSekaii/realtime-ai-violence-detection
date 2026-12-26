# Model Weights & ONNX Blueprints

Model checkpoints (`.pt`, `.pth`), ONNX blueprints (`.onnx`), and compiled TensorRT engines (`.engine`) are excluded from Git tracking.

## Default Dec 2026 Baseline Files (`weights/`)

- **Stage 1 (`384x640`, FP16, `conf=0.20`, `nms_iou=0.50`, CUDA Graph):**
  - `stage1_26n_story_v2_nogrip_fp16.onnx` (ONNX blueprint)
  - `stage1_26n_story_v2_nogrip_best.pt` (PyTorch fallback)
  - `stage1_26n_story_v2_nogrip.engine` (auto-compiled locally on first TensorRT run)
- **Stage 2a (`384x640`, FP16 + Direct ByteTrack, CUDA Graph):**
  - `yolo26n-pose_kd26x_fp16_fp16.onnx` (ONNX blueprint)
  - `yolo26n-pose_kd26x_fp16_best.pt` (PyTorch fallback)
  - `yolo26n-pose_kd26x_fp16.engine` (auto-compiled locally on first TensorRT run)
- **Stage 2b (`gd2_story_v2` 3-model Story-Structured Triplet + 25-Concept Temporal Story-CBN, calibrated at `normal_q99 = 1.9051`):**
  - `poseconv3d_tier3_gd2_story_v2.{onnx,pth,engine}` + `reference_data_poseconv3d_tier3_gd2_story_v2.pt`
  - `poseconv3d_dt3_gd2_story_v2.{onnx,pth,engine}` + `reference_data_poseconv3d_dt3_gd2_story_v2.pt`
  - `stgcn_gd2_story_v2.{onnx,pth,engine}` + `reference_data_stgcn_gd2_story_v2.pt`

## Optional Registered Alternatives

- **Stage 1 (`--stage1-weights`):**
  - `stage1_hc_story_v2_2ep.{engine,_fp16.onnx,_best.pt}` — `1.70M` P3+P4-headcut (P5 removed, `1.20×` pure-GPU speedup, `11` raw confuser hits)
  - `stage1_yolo26n_p3p4_nop5bb_kd26x_fp16.{engine,_fp16.onnx,_best.pt}` — `0.57M` pure Conv+SPPF (no attention, `1.62×` pure-GPU speedup)
  - `stage1_yolo26n_kd26x_fp16.{engine,_fp16.onnx,_best.pt}` — prior Dec 4 baseline (`conf=0.22`)
- **Stage 2b (`--stage2-models`):**
  - `gd2_story_v1` (quad Story-CBN, `normal_q99 = 1.7976`), `gd2_v2` (fast RMD + `tri_gd2` + causal EMA `0.75`), `gd2_v1`, and `relabel_v1`

On first launch in TensorRT mode (`run_webcam_tensorrt.bat` or `--backend tensorrt`), `src/engine_builder.py` automatically compiles hardware-specific FP16 `.engine` binaries from the `.onnx` blueprints for your local GPU and captures CUDA Graphs via `src/trt_runner.py`.
