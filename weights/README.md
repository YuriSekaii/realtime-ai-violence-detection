# Model Weights & ONNX Blueprints

Model checkpoints (`.pt`, `.pth`), ONNX blueprints (`.onnx`), and compiled TensorRT engines (`.engine`) are excluded from Git tracking.

## Expected Dec 2026 Baseline Files (`weights/`)

- **Stage 1 (`384x640`, FP16, `conf=0.22`, `nms_iou=0.50`):**
  - `stage1_yolo26n_kd26x_fp16_fp16.onnx` (ONNX blueprint)
  - `stage1_yolo26n_kd26x_fp16_best.pt` (PyTorch fallback)
  - `stage1_yolo26n_kd26x_fp16.engine` (auto-compiled locally on first TensorRT run)
- **Stage 2a (`384x640`, FP16 + ByteTrack):**
  - `yolo26n-pose_kd26x_fp16_fp16.onnx` (ONNX blueprint)
  - `yolo26n-pose_kd26x_fp16_best.pt` (PyTorch fallback)
  - `yolo26n-pose_kd26x_fp16.engine` (auto-compiled locally on first TensorRT run)
- **Stage 2b (`relabel_v1` 3-model output blend, calibrated at `normal_q99 = 2.3663`):**
  - `poseconv3d_tier3_relabel_v1.{onnx,pth,engine}` + `reference_data_poseconv3d_tier3_relabel_v1.pt`
  - `poseconv3d_dt3_relabel_v1.{onnx,pth,engine}` + `reference_data_poseconv3d_dt3_relabel_v1.pt`
  - `stgcn_relabel_v1.{onnx,pth,engine}` + `reference_data_stgcn_relabel_v1.pt`

On first launch in TensorRT mode (`run_webcam_tensorrt.bat` or `--backend tensorrt`), `src/engine_builder.py` automatically compiles hardware-specific FP16 `.engine` binaries from the `.onnx` blueprints for your local GPU.
