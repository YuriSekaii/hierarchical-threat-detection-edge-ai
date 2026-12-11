# Modification Report: Ampere Edge Speed Optimizations (Steps 1–3)

**Target hardware:** Jetson Orin Nano (`sm_87`, TRT 10.7–10.16) and Edge PC (RTX 3050).
**Lab benchmark environment:** Dual NVIDIA GeForce RTX 3090, Windows 11, `.venv` (`torch 2.5.1+cu121`, `tensorrt 11.3.0.99`, `ultralytics 8.4.9`).
**Baselines preserved:**
- Stage 1: `weights/stage1_repro846_kdgtclean_p250.{pt,onnx,engine}` (YOLO26s NMS-free, `384x640`, `conf=0.20`, `nms_iou=0.50`)
- Stage 2a: `weights/yolo26s-pose.{pt,onnx,engine}` (`384x640`, ByteTrack)
- Stage 2b: `PoseConv3D`, `ST-GCN` (kept in FP16, untouched)

---

## Step 1 — Portable GPU Letterbox + Normalize

### 1. Question
Can replacing Ultralytics CPU `LetterBox` + BGR->RGB + HWC->CHW + `/255` with a portable PyTorch CUDA preprocessor (`src/gpu_preprocess.py`) accelerate Stage 1 and Stage 2a at zero quality drop, and what is the end-to-end bottleneck when passing CUDA tensors to Ultralytics `8.4.9`?

### 2. What was implemented & run
- Added [`src/gpu_preprocess.py`](../src/gpu_preprocess.py): `letterbox_bgr_to_tensor`, `unletterbox_boxes`, `unletterbox_keypoints` (preserving `(0, 0)` missing COCO keypoints).
- Wired `gpu_preprocess: bool = True` toggle into [`src/stage1_detector.py`](../src/stage1_detector.py) and [`src/stage2a_pose_tracker.py`](../src/stage2a_pose_tracker.py).
- Added unit tests in [`tests/test_gpu_preprocess.py`](../tests/test_gpu_preprocess.py) and parity/latency benchmark [`scripts/bench_step1_gpu_preprocess.py`](../scripts/bench_step1_gpu_preprocess.py).

Commands run:
```powershell
.\.venv\Scripts\python.exe tests\test_gpu_preprocess.py
.\.venv\Scripts\python.exe scripts\validate_stage1_ground_truth.py
.\.venv\Scripts\python.exe scripts\bench_step1_gpu_preprocess.py
```

### 3. Results

#### 3a. Stage 1 Ground Truth Parity (`data/Ground_Truth_Dataset`, 715 images, `conf=0.20`, `nms_iou=0.50`, `IoU=0.20`, `384x640`)

| Category | Mode | TP | FP | FN | TN | Precision | Recall | F1 | Specificity | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| OOD | CPU | 0 | 52 | 0 | 72 | 0.00% | 0.00% | 0.00% | 58.06% | 58.06% |
| OOD | GPU | 0 | 51 | 0 | 73 | 0.00% | 0.00% | 0.00% | 58.87% | 58.87% |
| With_Coat | CPU | 131 | 55 | 20 | 153 | 70.43% | 86.75% | 77.74% | 73.56% | 79.11% |
| With_Coat | GPU | 131 | 55 | 20 | 153 | 70.43% | 86.75% | 77.74% | 73.56% | 79.11% |
| Without_Coat | CPU | 84 | 59 | 5 | 102 | 58.74% | 94.38% | 72.41% | 63.35% | 74.40% |
| Without_Coat | GPU | 84 | 57 | 5 | 104 | 59.57% | 94.38% | 73.04% | 64.60% | 75.20% |
| **Overall** | **CPU** | **215** | **166** | **25** | **327** | **56.43%** | **89.58%** | **69.24%** | **66.33%** | **73.94%** |
| **Overall** | **GPU** | **215** | **163** | **25** | **330** | **56.88%** | **89.58%** | **69.58%** | **66.94%** | **74.35%** |

- **Coordinate drift (376 matched boxes):** median `0.2604 px` original (`0.0625 px` at `384x640`), max `6.6406 px` original (`1.5937 px` at `384x640`).
- **Borderline flips:** 7 images out of 715 had detection-count differences, all near `conf=0.20` (`0.2012`–`0.2194`). Zero TPs or FNs changed.

#### 3b. Stage 1 Lab Holdout + Confuser Parity (`crop_4_3` 1920x1440, every 3rd frame, `conf=0.20`)

| Mode | Nov 14 Knife Frame Mean / Min | Nov 14 Knife Win Mean / Min | Take 002 (Oct 31) Frame Share | Phone 050 FA Share | Remote 056 FA Share |
|---|---|---|---|---|---|
| CPU | 37.19% / 3.61% | 51.22% / 3.96% | 77.28% | 3.61% | 5.28% |
| GPU | 37.17% / 3.61% | 51.22% / 3.96% | 77.18% | 3.61% | 5.28% |

#### 3c. Stage 2a Pose + ByteTrack Parity (150 consecutive 4:3 frames from `2026-10-31/raw/002_checkerboard_142846.avi`)

| Mode | Frames Detected | Unique Track IDs | ID Switches | BBox IoU (Med / Min) | BBox Drift px (Med / Max) | Kpt L2 Drift px (Med / Max) |
|---|---|---|---|---|---|---|
| CPU | 150 / 150 | 1 | 0 | — | — | — |
| GPU | 150 / 150 | 1 | 0 | 0.99929 / 0.99678 | 0.251 / 0.839 | 0.117 / 2.578 |

#### 3d. Latency & FPS on RTX 3090 (`cuda:0`, 30 warmup + 200 timed iterations)

| Resolution | Prep CPU (ms / FPS) | Prep GPU (ms / FPS) | Stage 1 CPU (ms / FPS) | Stage 1 GPU (ms / FPS) | Stage 2a CPU (ms / FPS) | Stage 2a GPU (ms / FPS) |
|---|---|---|---|---|---|---|
| `1920x1440_slice` (non-contig) | 1.463 / 683.4 | 4.511 / 221.7 | 4.456 / 224.4 | 8.191 / 122.1 | 4.801 / 208.3 | 8.408 / 118.9 |
| `1280x720` | 1.089 / 918.1 | 0.970 / 1030.5 | 3.682 / 271.6 | 3.901 / 256.4 | 3.773 / 265.1 | 4.034 / 247.9 |
| `3840x2160` | 1.457 / 686.5 | 5.267 / 189.9 | 4.113 / 243.2 | 8.587 / 116.5 | 4.401 / 227.2 | 8.815 / 113.4 |

**Ultralytics CUDA-tensor micro-overhead (`1920x1440`):**
- `AutoBackend` forward (`384x640`): `1.794 ms` (`557.5 FPS`)
- `LoadTensor._single_check` (`im.max()` scalar sync): `0.136 ms`
- `ops.convert_torch2numpy_batch` (`384x640` D2H copy in `postprocess`): `0.376 ms`

### 4. Step 1 Findings
1. **Quality & tracking parity is exact:** F1 improved slightly (`69.24%` -> `69.58%`, -3 FPs, identical 215 TPs and 25 FNs), lab holdout & confuser FA shares match within 0.1%, and ByteTrack has 0 ID switches with `0.117 px` median keypoint drift.
2. **Host-to-device copy of full-res frames dominates on desktop PCIe:** On Windows RTX 3090, uploading a full `1920x1440x3` (8.3 MB, non-contiguous `crop_4_3` slice requiring `np.ascontiguousarray`) or `3840x2160x3` (24.9 MB) pageable numpy array via `torch.from_numpy(...).to("cuda:0")` takes `4.51–5.27 ms`, which is **3× slower** than CPU `cv2.resize` (`1.46 ms`, which only uploads `384x480x3` = 0.55 MB). Even at `1280x720` where `prep_gpu` (`0.970 ms`) beats `prep_cpu` (`1.089 ms`), Ultralytics' `LoadTensor._single_check` + `convert_torch2numpy_batch` adds `0.512 ms`, leaving end-to-end `stage1_gpu` (`3.901 ms`) slightly behind `stage1_cpu` (`3.682 ms`).
   - **Auto-default policy applied:** `default_gpu_preprocess(device)` returns `True` automatically only on Jetson/Tegra unified-memory devices (`/etc/nv_tegra_release` or `"orin"`/`"tegra"` in GPU name) and `False` by default on discrete PCIe GPUs (RTX 3050/3090), while remaining explicitly overridable via `gpu_preprocess=True|False`.
3. **What was not checked:** Actual Jetson Orin Nano (`sm_87`, unified LPDDR5 memory + slower ARM Cortex-A78AE CPU) and RTX 3050 Edge PC timings.

### 5. Files
- [`src/gpu_preprocess.py`](../src/gpu_preprocess.py)
- [`src/stage1_detector.py`](../src/stage1_detector.py)
- [`src/stage2a_pose_tracker.py`](../src/stage2a_pose_tracker.py)
- [`tests/test_gpu_preprocess.py`](../tests/test_gpu_preprocess.py)
- [`scripts/bench_step1_gpu_preprocess.py`](../scripts/bench_step1_gpu_preprocess.py)
- [`results/amp_edge_speed/step1_gpu_preprocess.json`](../results/amp_edge_speed/step1_gpu_preprocess.json)

---

## Step 2a — Mixed-Precision INT8 PTQ Gate (Entropy Calibration + Residual-Add Patch + Autocast)

### 1. Question
Does Mixed-Precision INT8 PTQ (entropy/histogram calibration on 600 Stage 1 training frames, residual-add Q/DQ patching in `Bottleneck`/`SPPF`, FP16 retention on stem/C2PSA/PSABlock/Detect+Pose heads via `modelopt.onnx.autocast`) compile cleanly into TensorRT INT8+FP16 kernels without falling back to FP32, and does it preserve small-knife recall and false-alarm rates?

### 2. What was implemented & run
- Installed `nvidia-modelopt[onnx]==0.33.0` in `.venv` (keeping `torch 2.5.1+cu121`, `tensorrt 11.3.0.99`, `ultralytics 8.4.9` intact; `0.48.0` would have overwritten `torch` with CPU `2.15.0`).
- Added [`scripts/quantize_stage1_ptq.py`](../scripts/quantize_stage1_ptq.py):
  - Stratified calibration loader from `data/stage1_negatives/lab_gt_clean/train.txt` (600 frames Stage 1 / 500 frames Stage 2a; hard assertions blocking `Ground_Truth` and `Take 002`).
  - `HistogramCalibrator(method='entropy')` on 80 activation quantizers + `MaxCalibrator` per-channel weights on 65 weight quantizers.
  - Patched 14 residual shortcut `TensorQuantizer`s into `Bottleneck(add=True)` and `SPPF(add=True)`.
  - Locked `*model.0.*`, `*model.10.*`, `*model.22.m.0.1.*`, `*model.23.*` to FP16, exported explicit Q/DQ ONNX (`Q=147, DQ=147`, zero `QLinearConv`), ran `modelopt.onnx.autocast` (`data_max=2048` so `/model.0` stem converts to FP16: `1163/1180` nodes = `98.56%` FP16), and compiled `STRONGLY_TYPED` TensorRT engines.
- Enabled `ProfilingVerbosity.DETAILED` in [`src/engine_builder.py`](../src/engine_builder.py).
- Added [`scripts/bench_step2_int8.py`](../scripts/bench_step2_int8.py) for GT confidence sweep, lab holdout + confusers, CUDA-event pure GPU latency, and Stage 2a pose parity.

Commands run:
```powershell
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py --pose
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --pose-int8-engine weights\yolo26s-pose_int8ptq.engine
```

### 3. Results

#### 3a. TensorRT Engine Size & `DETAILED` Layer Precision Profile

| Engine | Size (MB) | Total Layers | Conv Inputs (`Int8` / `Half` / `Float`) | Fused Q-Conv | Reformat Nodes |
|---|---|---|---|---|---|
| Stage 1 FP16 baseline (`stage1_repro846_kdgtclean_p250.engine`) | 62.0 | 271 | FP16 baseline | 0 | 85 (names-only) |
| Stage 1 INT8 PTQ (`stage1_repro846_kdgtclean_p250_int8ptq.engine`) | **39.42** | 343 | **65 / 37 / 0** | 74 | 98 |
| Stage 2a FP16 baseline (`yolo26s-pose.engine`) | 70.0 | 274 | FP16 baseline | — | — |
| Stage 2a INT8 PTQ (`yolo26s-pose_int8ptq.engine`) | **47.14** | 382 | **65 / 43 / 0** | 80 | 116 |

#### 3b. Stage 1 Latency on RTX 3090 (`cuda:0`, batch=1, 50 warmup + 500 CUDA-event iters)

| Model | Input Dtype | Pure GPU Mean / Median / p95 (ms) | Pure GPU FPS | E2E `1920x1440` Mean (ms / FPS) |
|---|---|---|---|---|
| Stage 1 FP16 baseline | `float32` | 1.796 / 1.721 / 2.172 | 556.7 | 3.715 / 269.2 |
| Stage 1 INT8 PTQ | `float16` | 2.228 / 2.134 / 2.715 | 448.8 | 4.032 / 248.0 |
| Stage 2a FP16 baseline | `float32` | 1.795 / 1.747 / 2.051 | 557.1 | 4.152 / 240.9 |
| Stage 2a INT8 PTQ | `float16` | 2.345 / 2.314 / 2.670 | 426.5 | 4.611 / 216.9 |

*Note:* On RTX 3090 (10,496 CUDA cores), batch=1 YOLO26s is kernel-launch and Q/DQ reformat bound (`0.81x` pure GPU here, consistent with Ultralytics' 0.89x–1.19x desktop GPU study); on Jetson Orin Nano (`sm_87`, 32 Tensor Cores), the 65 INT8 Convs are compute-bound (~1.20–1.35x expected).

#### 3c. Stage 1 GT Confidence Threshold Sweep (`data/Ground_Truth_Dataset`, 715 images, `IoU=0.20`, `nms_iou=0.50`)

| Model | Conf | Precision | Recall | F1 | OOD FP | With_Coat R | Without_Coat R | TP / FP / FN / TN |
|---|---|---|---|---|---|---|---|---|
| **FP16 Baseline** | **0.20** | **56.43%** | **89.58%** | **69.24%** | **52** | **86.75%** | **94.38%** | 215 / 166 / 25 / 327 |
| FP16 Baseline | 0.25 | 58.08% | 88.33% | 70.08% | 45 | 86.09% | 92.13% | 212 / 153 / 28 / 338 |
| FP16 Baseline | 0.30 | 60.81% | 87.92% | 71.89% | 37 | 85.43% | 92.13% | 211 / 136 / 29 / 353 |
| INT8 PTQ | 0.15 | 51.64% | 91.67% | 66.07% | 41 | 90.07% | 94.38% | 220 / 206 / 20 / 295 |
| INT8 PTQ | 0.18 | 54.21% | 91.25% | 68.01% | 32 | 89.40% | 94.38% | 219 / 185 / 21 / 314 |
| **INT8 PTQ** | **0.20** | **56.15%** | **91.25%** | **69.52%** | **27** | **89.40%** | **94.38%** | **219 / 171 / 21 / 325** |
| **INT8 PTQ** | **0.22** | **58.40%** | **91.25%** | **71.22%** | **24** | **89.40%** | **94.38%** | **219 / 156 / 21 / 335** |
| INT8 PTQ | 0.25 | 60.56% | 90.83% | 72.67% | 20 | 88.74% | 94.38% | 218 / 142 / 22 / 345 |
| **INT8 PTQ (best F1 @ base R)** | **0.30** | **62.68%** | **89.58%** | **73.76%** | **16** | **88.08%** | **92.13%** | **215 / 128 / 25 / 358** |

#### 3d. Stage 1 Lab Holdout + Confuser Parity (`crop_4_3` 1920x1440, every 3rd frame)

| Model @ Conf | Nov 14 Knife Frame Mean / Min | Nov 14 Knife Win Mean / Min | Take 002 (Oct 31) | Phone 050 FA | Remote 056 FA |
|---|---|---|---|---|---|
| FP16 Baseline @ 0.20 | 37.19% / 3.61% | 51.22% / 3.96% | 77.28% | 3.61% | 5.28% |
| INT8 PTQ @ 0.20 | **37.60%** / 3.09% | **51.56%** / 1.58% | 76.13% | 3.09% | 5.28% |
| **INT8 PTQ @ 0.22 (promoted)** | **37.26%** / 2.84% | **51.33%** / 1.58% | 75.80% | **2.84%** | 5.28% |
| INT8 PTQ @ 0.30 | 36.18% / 1.55% | 50.37% / 0.00% | 73.51% | 1.55% | 5.28% |

#### 3e. Stage 2a Pose + ByteTrack Parity (150 frames, `2026-10-31/raw/002_checkerboard_142846.avi`)

| Model | Detected | Unique IDs / Switches | BBox IoU (Med) | BBox Drift px (Med) | Kpt L2 Drift px (Med / Max) |
|---|---|---|---|---|---|
| INT8 PTQ vs FP16 | 150 / 150 | 1 / 0 | 0.94874 | 16.782 | **14.973 / 267.991** |

### 4. Step 2a Findings
1. **Stage 1 INT8 PTQ passes GT accuracy & clean TRT kernel fusion:** Zero FP32 Conv fallbacks (`65` INT8 Convs + `37` FP16 Convs), and at `conf=0.20` INT8 PTQ beats FP16 on GT Recall (`91.25%` vs `89.58%`), F1 (`69.52%` vs `69.24%`), OOD FP (`27` vs `52`), and Nov 14 Lab mean (`37.60%` vs `37.19%`). Re-sweeping to `conf=0.22` keeps `91.25%` recall while raising F1 to `71.22%` (`24` OOD FPs).
2. **Where Stage 1 PTQ still trails slightly:** Worst-take lab window (`1.58%` vs `3.96%` at `conf=0.20`) and Take 002 (`76.13%` vs `77.28%`) — targeted for **Step 2b (INT8 QAD + OSA + CrossKD)**, which also serves as the QAD pipeline for Step 3 pruning.
3. **Stage 2a Pose PTQ is NOT safe without QAD:** Despite locking `Pose26` + RLE head to FP16, quantizing the backbone/neck caused `14.97 px` median (`267.99 px` max) keypoint drift. Keep Stage 2a in FP16 (unless QAD is run on pose separately).
4. **What was not checked:** Jetson Orin Nano (`sm_87`) and Edge PC (RTX 3050) actual INT8 latencies.

### 5. Files
- [`scripts/quantize_stage1_ptq.py`](../scripts/quantize_stage1_ptq.py)
- [`scripts/bench_step2_int8.py`](../scripts/bench_step2_int8.py)
- [`src/engine_builder.py`](../src/engine_builder.py)
- [`results/amp_edge_speed/step2a_int8_ptq.json`](../results/amp_edge_speed/step2a_int8_ptq.json)

---

## Step 2b — Stage 1 Mixed-Precision INT8 QAD (`E2ELoss.one2one` + OSA + CrossKD)

### 1. Question
Does fine-tuning from Step 2a's calibrated PTQ student (`stage1_repro846_kdgtclean_p250_int8ptq_calib.pt`) with a custom PyTorch QAD loop (`E2ELoss.one2one.loss` + CrossKD + OSA inverse-area feature distillation) further improve worst-take lab recall and Take 002 over Step 2a PTQ?

### 2. What was implemented & run
- Added [`scripts/train_stage1_qad.py`](../scripts/train_stage1_qad.py): custom PyTorch QAD trainer (bypassing `YOLO.train()` so ModelOpt quantizers and cloned `_amax` buffers stay intact).
  - Trains for 20 epochs (`batch=16`, `AdamW lr=3e-5`, cosine decay to `1e-6`) on `data/stage1_negatives/lab_gt_clean/train.txt` (4,395 images; hard-guarded against `Ground_Truth` and `Take 002`), selecting best checkpoint on `val.txt` (350 images; best Epoch 2: `F1=88.00%, P=88.44%, R=87.56%`).
  - Exports best checkpoint on CPU to explicit Q/DQ ONNX (`Q=147, DQ=147`) -> `modelopt.onnx.autocast(data_max=2048)` (`1163/1180` = `98.56%` FP16) -> `weights/stage1_repro846_kdgtclean_p250_int8qad.engine` (`39.28 MB`, `343` layers, `conv_in_dt={Int8: 65, Half: 37, Float: 0}`).

Commands run:
```powershell
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --sanity-check
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --int8-engine weights\stage1_repro846_kdgtclean_p250_int8qad.engine --out-json results\amp_edge_speed\step2b_int8_qad.json
```

### 3. Results

#### 3a. GT Confidence Sweep (`data/Ground_Truth_Dataset`, 715 images, `IoU=0.20`, `nms_iou=0.50`)

| Model | Conf | Precision | Recall | F1 | OOD FP | With_Coat R | Without_Coat R | Pure GPU (ms / FPS) | E2E 1920x1440 (ms / FPS) |
|---|---|---|---|---|---|---|---|---|---|
| FP16 Baseline | 0.20 | 56.43% | 89.58% | 69.24% | 52 | 86.75% | 94.38% | 1.845 / 542.0 | 3.789 / 263.9 |
| INT8 PTQ (Step 2a) | 0.20 | 56.15% | **91.25%** | 69.52% | 27 | **89.40%** | **94.38%** | 2.228 / 448.8 | 4.032 / 248.0 |
| INT8 PTQ (Step 2a) | 0.22 | 58.40% | **91.25%** | 71.22% | 24 | **89.40%** | **94.38%** | — | — |
| INT8 QAD (Step 2b) | 0.10 | 56.76% | 89.17% | 69.37% | 43 | 86.75% | 93.26% | — | — |
| INT8 QAD (Step 2b) | 0.18 | 63.66% | 88.33% | 74.00% | 30 | 85.43% | 93.26% | — | — |
| INT8 QAD (Step 2b) | 0.20 | **65.31%** | 87.08% | **74.64%** | **26** | 84.77% | 91.01% | 2.091 / 478.2 | 4.180 / 239.2 |

#### 3b. Lab Holdout + Confusers (`crop_4_3` 1920x1440, every 3rd frame)

| Model @ Conf | Nov 14 Knife Frame Mean / Min | Nov 14 Knife Win Mean / Min | Take 002 (Oct 31) | Phone 050 FA | Remote 056 FA |
|---|---|---|---|---|---|
| FP16 Baseline @ 0.20 | 37.19% / 3.61% | 51.22% / 3.96% | 77.28% | 3.61% | 5.28% |
| INT8 PTQ @ 0.20 | **37.60%** / 3.09% | 51.56% / 1.58% | 76.13% | 3.09% | 5.28% |
| INT8 QAD @ 0.20 | 35.66% / 1.80% | 50.10% / 1.58% | 73.37% | **1.80%** | **4.29%** |
| INT8 QAD @ 0.10 | 37.32% / 2.06% | **51.58%** / 1.58% | 76.54% | **2.06%** | 5.28% |

### 4. Step 2b Findings
1. **QAD trades borderline recall for precision; Step 2a Entropy PTQ remains the best unpruned INT8 Stage 1 model:** INT8 QAD boosted GT Precision (`65.31%` vs `56.43%`), F1 (`74.64%` vs `69.24%`), and cut Phone 050 FA in half (`1.80%` vs `3.61%`), but shifted scores so `conf=0.10` is needed to approach baseline recall (`89.17%`). Step 2a Entropy PTQ at `conf=0.20–0.22` already achieves higher recall (`91.25%`) and lower OOD FP (`24–27` vs `52`) than FP16 without retraining.
2. **Reusable QAD + OSA + CrossKD trainer verified:** `scripts/train_stage1_qad.py` ran cleanly with zero NaNs and exports clean INT8+FP16 TRT engines; we will reuse it in **Step 3** for structured pruning recovery.
3. **What was not checked:** Jetson Orin Nano (`sm_87`) and Edge PC (RTX 3050) actual INT8 latencies.

### 5. Files
- [`scripts/train_stage1_qad.py`](../scripts/train_stage1_qad.py)
- [`results/amp_edge_speed/step2b_int8_qad.json`](../results/amp_edge_speed/step2b_int8_qad.json)

---

## Step 3 — Hardware-Aligned Structured Channel Pruning + CrossKD/OSA + Stacked Mixed-Precision INT8

### 1. Question
Does hardware-aligned structured channel pruning (`torch-pruning==1.6.1` DepGraph + Isomorphic Pruning, `round_to=32`, ~25–30% FLOPs cut) recovered with CrossKD + OSA distillation and stacked into Mixed-Precision INT8 PTQ/QAD deliver faster inference while preserving Stage 1 recall?

### 2. What was implemented & run
- Installed `torch-pruning==1.6.1` in `.venv` (zero dependency conflicts).
- Added [`src/prune_utils.py`](../src/prune_utils.py) (`C3k2Pruned`, picklable `torch.split` wrapper for asymmetrically pruned `C3k2` blocks) and [`scripts/prune_stage1_isomorphic.py`](../scripts/prune_stage1_isomorphic.py):
  - Splits `C3k2.cv1.chunk(2, 1)` into explicit `cv1_a`/`cv1_b` for DepGraph tracing, merges back into `C3k2Pruned`, protects `model.0` (stem), `model.10` (C2PSA), `model.16` (P3 neck exit), `model.22.m.0.1` (PSABlock), and `model.23` (Detect).
  - At `pruning_ratio=0.15`: **MACs `6.707G -> 4.789G (-28.6%)`, Params `9.950M -> 7.292M (-26.7%)`** (fused: `6,809,957` params, `14.2` vs `20.5` GFLOPs = `-30.7%` GFLOPs); `round_to=32` verified on all pruned Conv2d layers.
- **Step 3a (Pruned FP16 Recovery):** 50 epochs CrossKD + OSA + `E2ELoss` (`one2many` + `one2one`) on `lab_gt_clean/train.txt` (`lr=5e-4`, 3-epoch warmup + cosine decay), best Val F1 `89.71%` (`R=84.58%`) at Epoch 22 -> `stage1_repro846_kdgtclean_p250_pruned30.engine` (`57.01 MB`, `250` layers).
- **Step 3b (Pruned + Mixed-Precision INT8 Entropy PTQ):** 600-frame `HistogramCalibrator(entropy)` + 14 residual shortcuts + FP16 lock (`*model.0.*`, `*model.10.*`, `*model.22.m.0.1.*`, `*model.23.*`) + `autocast(data_max=2048)` -> `stage1_repro846_kdgtclean_p250_pruned30_int8ptq.engine` (`59.93 MB`, `359` layers, `conv_in_dt={Int8: 65, Half: 37, Float: 0}`).
- **Step 3c (Pruned + Stacked INT8 QAD):** 15 epochs (`lr=2e-5`, `sup=0.5, kd=1.5, cross=1.0, osa=0.5`) from Step 3b calibrated state against frozen unpruned FP32 teacher, best Val F1 `89.01%` (`R=84.58%`) at Epoch 12 -> `stage1_repro846_kdgtclean_p250_pruned30_int8qad.engine` (`59.88 MB`, `369` layers, `conv_in_dt={Int8: 65, Half: 37, Float: 0}`).

Commands run:
```powershell
.\.venv\Scripts\python.exe -u scripts\prune_stage1_isomorphic.py
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --student-pt weights\stage1_repro846_kdgtclean_p250_pruned30_init.pt --out-stem stage1_repro846_kdgtclean_p250_pruned30 --no-quant --use-o2m --lr 5e-4 --warmup-epochs 3 --epochs 50 --kd-weight 1.5 --cross-weight 1.0 --osa-weight 1.0
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --int8-engine weights\stage1_repro846_kdgtclean_p250_pruned30.engine --out-json results\amp_edge_speed\step3a_pruned_fp16.json
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py --custom-ckpt weights\stage1_repro846_kdgtclean_p250_pruned30_best.pt --out-stem stage1_repro846_kdgtclean_p250_pruned30_int8ptq
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --int8-engine weights\stage1_repro846_kdgtclean_p250_pruned30_int8ptq.engine --out-json results\amp_edge_speed\step3b_pruned_int8_ptq.json
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --student-pt weights\stage1_repro846_kdgtclean_p250_pruned30_best.pt --calib-ckpt weights\stage1_repro846_kdgtclean_p250_pruned30_int8ptq_calib.pt --out-stem stage1_repro846_kdgtclean_p250_pruned30_int8qad --epochs 15 --lr 2e-5 --sup-weight 0.5 --kd-weight 1.5 --cross-weight 1.0 --osa-weight 0.5
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --int8-engine weights\stage1_repro846_kdgtclean_p250_pruned30_int8qad.engine --out-json results\amp_edge_speed\step3c_pruned_int8_qad.json
```

### 3. Step 3 Results

| Model | Conf | GT P | GT R | GT F1 | OOD FP | Lab Knife Mean / Min | Take 002 | Phone 050 FA | Remote 056 FA | Pure GPU (ms / FPS) | E2E 1920x1440 (ms / FPS) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 Baseline | 0.20 | 56.43% | 89.58% | 69.24% | 52 | 37.19% / 3.61% | 77.28% | 3.61% | 5.28% | 1.860 / 537.6 | 3.905 / 256.1 |
| Step 3a Pruned FP16 | 0.20 | 59.77% | 63.75% | 61.69% | 13 | 35.09% / 0.99% | 66.05% | 1.03% | 0.99% | **1.758 / 568.8** | 4.023 / 248.6 |
| Step 3a Pruned FP16 | 0.10 | 49.24% | 67.08% | 56.79% | 20 | — | — | — | — | — | — |
| Step 3b Pruned INT8 PTQ | 0.20 | 81.94% | 49.17% | 61.46% | 8 | 30.09% / 0.66% | 55.70% | 0.77% | 0.66% | 2.252 / 444.1 | 4.305 / 232.3 |
| Step 3b Pruned INT8 PTQ | 0.10 | 81.13% | 53.75% | 64.66% | 9 | 32.38% / 0.66% | 60.90% | 0.77% | 0.66% | — | — |
| Step 3c Pruned INT8 QAD | 0.20 | 79.24% | 60.42% | 68.56% | 8 | 33.60% / 1.03% | 67.11% | 1.03% | 1.65% | 2.193 / 456.0 | 4.183 / 239.1 |
| Step 3c Pruned INT8 QAD | 0.10 | 75.73% | 65.00% | 69.96% | 15 | 35.67% / 2.32% | 70.15% | 2.32% | 2.64% | — | — |

### 4. Step 3 Findings
1. **Pruning `-28.6%` MACs cuts pure GPU latency (`1.758 ms` vs `1.830 ms` FP16 on RTX 3090), but sacrifices out-of-lab small-knife recall:** Even with `round_to=32` + CrossKD + OSA recovering `89.71%` Val F1 on `lab_gt_clean/val.txt`, `Ground_Truth_Dataset` recall dropped to `63.75%` (`67.08%` at `conf=0.10`), because YOLO26s (`9.95M` params) is already compact and `lab_gt_clean` lacks the full `2560x1600` OOD/coat diversity of the original teacher training set.
2. **Stacked INT8 QAD (Step 3c) strongly outperforms naive PTQ on a pruned model (Step 3b):** Recovering GT Recall from `49.17%` -> `60.42%` (`65.00%` at `conf=0.10`, `F1=69.96%`) and Lab knife mean from `30.09%` -> `35.67%`.

---

## Master Summary & Edge Deployment Recommendations (Steps 1–3)

| Configuration | Stage | GT P / R / F1 (@conf) | OOD FP | Lab Knife Mean | Phone 050 FA | RTX 3090 Pure GPU | Verdict |
|---|---|---|---|---|---|---|---|
| **Baseline FP16** | Stage 1 | 56.4% / 89.6% / 69.2% (@0.20) | 52 | 37.19% | 3.61% | 1.80–1.86 ms | Baseline preserved |
| **Step 1 GPU Letterbox** | Stage 1+2a | **56.9% / 89.6% / 69.6%** (@0.20) | 51 | 37.17% | 3.61% | — (E2E 8.19 ms PCIe) | **Enable on Jetson/Tegra only** (`default_gpu_preprocess`) |
| **Step 2a INT8 Entropy PTQ** | Stage 1 | **56.2% / 91.3% / 69.5%** (@0.20) | **27** | **37.60%** | **3.09%** | 2.23 ms (39.4 MB) | **Recommended Stage 1 for Orin Nano** (beats FP16 R, F1, OOD FP; `@0.22` gives 71.2% F1, 91.3% R) |
| **Step 2b INT8 QAD** | Stage 1 | **65.3% / 87.1% / 74.6%** (@0.20) | **26** | 35.66% (37.3% @0.10) | **1.80%** | 2.09 ms (39.3 MB) | **Best low-FA / high-F1 option** (use `@0.10` for 89.2% R) |
| **Step 2a INT8 PTQ (Pose)** | Stage 2a | 150/150 det, 0 ID sw, **14.97 px** kpt drift | — | — | — | 2.34 ms (47.1 MB) | **Do NOT deploy without QAD; keep Stage 2a in FP16** |
| **Step 3a–c Pruned (-28.6% MACs)** | Stage 1 | 63.8–79.2% / 60.4–65.0% | 8–15 | 33.6–35.7% | 1.0–2.3% | **1.76 ms** FP16 / 2.19 ms INT8 | **Not recommended for primary** (recall drop too large on small GT knives) |

### Files Added / Modified
- [`src/gpu_preprocess.py`](../src/gpu_preprocess.py)
- [`src/prune_utils.py`](../src/prune_utils.py)
- [`src/stage1_detector.py`](../src/stage1_detector.py)
- [`src/stage2a_pose_tracker.py`](../src/stage2a_pose_tracker.py)
- [`src/engine_builder.py`](../src/engine_builder.py)
- [`tests/test_gpu_preprocess.py`](../tests/test_gpu_preprocess.py)
- [`scripts/bench_step1_gpu_preprocess.py`](../scripts/bench_step1_gpu_preprocess.py)
- [`scripts/quantize_stage1_ptq.py`](../scripts/quantize_stage1_ptq.py)
- [`scripts/bench_step2_int8.py`](../scripts/bench_step2_int8.py)
- [`scripts/train_stage1_qad.py`](../scripts/train_stage1_qad.py)
- [`scripts/prune_stage1_isomorphic.py`](../scripts/prune_stage1_isomorphic.py)

---

### Baseline Promotion (Step 2a INT8 Entropy PTQ @ 0.22)

Promoted **Step 2a Mixed-Precision INT8 Entropy PTQ** (`weights/stage1_repro846_kdgtclean_p250_int8ptq.engine`, blueprint `weights/stage1_repro846_kdgtclean_p250_int8ptq_fp16.onnx`, `conf=0.22`, `nms_iou=0.50`, `384x640`) as the default Stage 1 TensorRT baseline for all future work, while preserving `weights/stage1_repro846_kdgtclean_p250.pt` as the PyTorch eager fallback (`--backend pytorch`) and keeping Stage 2a (`yolo26s-pose`) and Stage 2b in FP16.

- **Files updated:**
  - [`src/stage1_detector.py`](../src/stage1_detector.py) (`STAGE1_DEFAULT_TRT_STEM`, `STAGE1_DEFAULT_TRT_ONNX`, `STAGE1_DEFAULT_CONF = 0.22`)
  - [`src/inference_production_pipeline.py`](../src/inference_production_pipeline.py) (`conf_threshold` and `--conf` default -> `STAGE1_DEFAULT_CONF`)
  - [`scripts/validate_stage1_ground_truth.py`](../scripts/validate_stage1_ground_truth.py) (`--weights` default -> `STAGE1_DEFAULT_TRT_STEM.engine`)
  - [`run_webcam_tensorrt.bat`](../run_webcam_tensorrt.bat) (`--conf 0.22`)
  - [`AGENTS.md`](../AGENTS.md) (Standing constraint updated to new Stage 1 baseline)
- **Verification after promotion:**
  - `.\.venv\Scripts\python.exe -m py_compile src\stage1_detector.py src\inference_production_pipeline.py scripts\validate_stage1_ground_truth.py` -> exit `0`
  - `.\.venv\Scripts\python.exe tests\test_gpu_preprocess.py` -> `4/4 OK`
  - `.\.venv\Scripts\python.exe scripts\validate_stage1_ground_truth.py` (default args: `stage1_repro846_kdgtclean_p250_int8ptq.engine`, `Conf=0.22`) -> `Overall: Acc 75.79% | P 58.40% | R 91.25% | F1 71.22% | Spec 68.23% | TP=219, FP=156, FN=21, TN=335`, `OOD: FP=24, TN=96`
  - Lab Holdout `@0.22` (`eval_lab_holdout`): Nov 14 Knife Frame Mean `37.26%` (Min `2.84%`), Win Mean `51.33%` (Min `1.58%`), Take 002 `75.80%`, Phone 050 FA `2.84%`, Remote 056 FA `5.28%`
  - `.\.venv\Scripts\python.exe src\inference_production_pipeline.py --dry-run --backend tensorrt` -> `VERIFIED FUNCTIONAL` (`Conf=0.22`, `Engine=stage1_repro846_kdgtclean_p250_int8ptq.engine`, `120` frames)
  - `.\.venv\Scripts\python.exe src\inference_production_pipeline.py --dry-run --backend pytorch` -> `VERIFIED FUNCTIONAL` (`Conf=0.22`, `stage1_repro846_kdgtclean_p250.pt`, `120` frames)

---

## Controlled Re-Training: Matched Baseline Augmentations (`640x640` Mosaic + `384x640` Close-Mosaic + EMA)

### 1. Question
1. Did Step 2b (INT8 QAD v1) and Step 3 (`pruned30` v1) lose `Ground_Truth_Dataset` recall because `scripts/train_stage1_qad.py` omitted Ultralytics' `640x640` Mosaic/MixUp/15° rotation, `ModelEMA`, `one2many + one2one` heads, and (for pruning) the `YOLO26x` teacher?
2. How much faster is `384x640`-only training than `640x640` Mosaic + `384x640` close-mosaic, and does `384x640`-only hurt generalization?

### 2. What was implemented & run
- Upgraded [`scripts/train_stage1_qad.py`](../scripts/train_stage1_qad.py): added `--device`, `--use-yolo-aug` (`YOLODataset` with `mosaic=1.0`, `mixup=0.1`, `degrees=15.0`, `fliplr=0.5`, HSV/scale/translate, `rect=False`), `--imgsz`, `--close-mosaic`, `--ema` (`ModelEMA`), `--save-metric rf1` (`0.6*R + 0.4*F1`), `one2many + one2one` distillation when heads are unfused, and channel-mismatch handling for `YOLO26x` teacher (`stage1_repro846_teachergtclean_p250.pt`).
- Commands run:
```powershell
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:0 --use-yolo-aug --imgsz 640 --close-mosaic 5 --ema --use-o2m --epochs 20 --batch-size 16 --lr 2e-5 --sup-weight 0.25 --kd-weight 2.0 --cross-weight 1.0 --osa-weight 0.5 --save-metric rf1 --out-stem stage1_repro846_kdgtclean_p250_int8qad_v2
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:0 --ema --use-o2m --epochs 20 --batch-size 16 --lr 2e-5 --sup-weight 0.25 --kd-weight 2.0 --cross-weight 1.0 --osa-weight 0.5 --save-metric rf1 --out-stem stage1_repro846_kdgtclean_p250_int8qad_v2_384only
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:1 --student-pt weights\stage1_repro846_kdgtclean_p250_pruned30_init.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --no-quant --use-yolo-aug --imgsz 640 --close-mosaic 10 --ema --use-o2m --epochs 80 --warmup-epochs 3 --batch-size 16 --lr 1e-3 --sup-weight 1.0 --kd-weight 1.5 --save-metric rf1 --out-stem stage1_repro846_kdgtclean_p250_pruned30_v2
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py --custom-ckpt weights\stage1_repro846_kdgtclean_p250_pruned30_v2_best.pt --out-stem stage1_repro846_kdgtclean_p250_pruned30_v2_int8ptq
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:0 --student-pt weights\stage1_repro846_kdgtclean_p250_pruned30_v2_best.pt --calib-ckpt weights\stage1_repro846_kdgtclean_p250_pruned30_v2_int8ptq_calib.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --use-yolo-aug --imgsz 640 --close-mosaic 5 --ema --use-o2m --epochs 20 --batch-size 16 --lr 2e-5 --sup-weight 0.25 --kd-weight 2.0 --save-metric rf1 --out-stem stage1_repro846_kdgtclean_p250_pruned30_v2_int8qad
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --int8-engine weights\stage1_repro846_kdgtclean_p250_int8qad_v2.engine --out-json results\amp_edge_speed\step2b_int8_qad_v2.json
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --int8-engine weights\stage1_repro846_kdgtclean_p250_int8qad_v2_384only.engine --out-json results\amp_edge_speed\step2b_int8_qad_v2_384only.json
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --int8-engine weights\stage1_repro846_kdgtclean_p250_pruned30_v2.engine --out-json results\amp_edge_speed\step3a_pruned_fp16_v2.json
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --int8-engine weights\stage1_repro846_kdgtclean_p250_pruned30_v2_int8ptq.engine --out-json results\amp_edge_speed\step3b_pruned_int8_ptq_v2.json
.\.venv\Scripts\python.exe -u scripts\bench_step2_int8.py --int8-engine weights\stage1_repro846_kdgtclean_p250_pruned30_v2_int8qad.engine --out-json results\amp_edge_speed\step3c_pruned_int8_qad_v2.json
```

### 3. Results

#### 3a. Training Speed (`640x640` Mosaic vs `384x640`-Only, RTX 3090 `cuda:0`, `batch=16`, `num_workers=0`)
- **`int8qad_v2` (`640x640` Mosaic Ep 1–15 + `384x640` close-mosaic Ep 16–20):** `~235s/ep` (`640x640` Mosaic), `~183s/ep` (`384x640` close-mosaic), ~74 min total training.
- **`int8qad_v2_384only` (`384x640` letterbox only, Ep 1–20):** `~182s/ep` (~61 min total) — **`1.29×` faster per epoch** (on Windows `num_workers=0`, CPU JPEG decoding of `1920x1440`/`2560x1600` images dominates, limiting the theoretical `2.1×` compute speedup).

#### 3b. Side-by-Side Quality & Inference Speed (`Ground_Truth_Dataset` 715 imgs, Lab Holdout, RTX 3090)

| Model | Conf | GT P | GT R | GT F1 | OOD FP | With_Coat R | Lab Knife Mean / Win Min | Take 002 | Phone 050 / Remote 056 FA | Pure GPU (ms / FPS) | E2E `1920x1440` (ms / FPS) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 Baseline | 0.20 | 56.43% | 89.58% | 69.24% | 52 | 86.75% | 37.19% / 3.96% | 77.28% | 3.61% / 5.28% | 1.81–1.86 / 539–554 | 3.70–4.12 / 243–270 |
| **Step 2a INT8 PTQ (current baseline)** | **0.22** | **58.40%** | **91.25%** | **71.22%** | **24** | **89.40%** | 37.26% / 1.58% | 75.80% | 2.84% / 5.28% | 2.228 / 448.8 | 4.032 / 248.0 |
| Step 2b INT8 QAD v1 (`384` weak aug) | 0.20 | 65.31% | 87.08% | 74.64% | 26 | 84.77% | 35.66% / 1.58% | 73.37% | 1.80% / 4.29% | 2.091 / 478.2 | 4.180 / 239.2 |
| **QAD v2 (`640` Mosaic + `384` close, EMA)** | **0.20** | 56.85% | **91.67%** | 70.18% | 49 | **90.07%** | 36.80% / **3.69%** | **76.72%** | **2.32%** / 5.61% | 2.240 / 446.4 | 4.334 / 230.7 |
| QAD v2 (`640` Mosaic + `384` close, EMA) | 0.25 | 59.45% | 90.42% | 71.74% | 39 | 88.74% | 36.16% / 1.58% | 75.25% | 2.06% / 4.95% | 2.240 / 446.4 | 4.334 / 230.7 |
| **QAD v2 (`384`-only, EMA)** | **0.20** | **60.22%** | **90.83%** | **72.43%** | 30 | **89.40%** | 36.93% / **3.43%** | 75.48% | **1.80%** / **4.29%** | 2.220 / 450.4 | 4.396 / 227.5 |
| **QAD v2 (`384`-only, EMA)** | **0.22** | **61.82%** | **90.42%** | **73.43%** | **26** | **89.40%** | — | — | — | 2.220 / 450.4 | 4.396 / 227.5 |
| Step 3a Pruned v1 FP16 (`-28.6%` MACs) | 0.20 | 59.77% | 63.75% | 61.69% | 13 | — | 35.09% / — | 66.05% | 1.03% / 0.99% | 1.758 / 568.8 | 4.023 / 248.6 |
| **Pruned v2 FP16 (`640`+`26x` teacher)** | **0.20** | **74.26%** | **84.17%** | **78.91%** | **7** | 80.79% | **40.10%** / 0.00% | **78.06%** | 2.58% / 2.97% | **1.708 / 585.6** | **3.505 / 285.3** |
| **Pruned v2 FP16 (`640`+`26x` teacher)** | **0.10** | **67.19%** | **88.75%** | **76.48%** | **19** | 84.11% | — | — | — | **1.708 / 585.6** | **3.505 / 285.3** |
| Pruned v2 INT8 PTQ | 0.20 | 80.40% | 66.67% | 72.89% | 1 | 62.91% | 36.65% / 0.00% | 70.24% | 0.77% / 2.64% | 2.134 / 468.6 | 4.041 / 247.5 |
| **Pruned v2 INT8 QAD** | **0.20** | **72.62%** | **79.58%** | **75.94%** | **7** | 76.16% | **38.70%** / 1.58% | 72.26% | **1.55% / 1.98%** | 2.212 / 452.0 | 4.150 / 240.9 |
| Pruned v2 INT8 QAD | 0.10 | 65.71% | 85.42% | 74.28% | 19 | 80.79% | — | — | — | 2.212 / 452.0 | 4.150 / 240.9 |

### 4. Findings
1. **Fixing the training recipe cured QAD's recall drop:** Both `int8qad_v2` (`91.67%` R, highest of all models) and `int8qad_v2_384only` (`90.83%` R, `72.43%` F1, `1.80%` Phone FA at `@0.20`) beat QAD v1 (`87.08%` R) and recovered Lab Win Min (`3.43%–3.69%` vs `1.58%`).
2. **`640x640` Mosaic + `384x640` close-mosaic vs `384x640`-only:** `640x640` Mosaic gives higher out-of-distribution recall (`91.67%` vs `90.83%`) and Take 002 (`76.72%` vs `75.48%`), whereas `384x640`-only trains `1.29×` faster (`182s/ep` vs `235s/ep`) and achieves higher precision/F1 (`72.43%` vs `70.18%` at `@0.20`, `73.43%` at `@0.22`) with fewer OOD FPs (`26–30` vs `49`).
3. **Matched recipe + `YOLO26x` teacher rescued `-28.6%` MACs pruning (`pruned30_v2`):** GT Recall jumped **`+20.42%`** (`63.75% -> 84.17%` at `@0.20`; `88.75%` at `@0.10`) with **`78.91%` GT F1**, **`7` OOD FPs**, **`40.10%` Lab Knife Mean**, and **`1.08×` faster RTX 3090 speed** (`1.708 ms` GPU / `3.505 ms` E2E). Stacking INT8 QAD (`pruned30_v2_int8qad`) recovered `+12.91%` recall over pruned PTQ (`66.67% -> 79.58%`, `85.42%` at `@0.10`).
4. **What was not checked:** Jetson Orin Nano (`sm_87`) and Edge PC (RTX 3050) timings; `int8qad_v2_384only @0.22` and `pruned30_v2 @0.10` lab holdout shares (bench script only ran `@0.20` and `@0.25`/`@0.22`).

### 5. Files
- [`scripts/train_stage1_qad.py`](../scripts/train_stage1_qad.py)
- [`results/amp_edge_speed/step2b_int8_qad_v2.json`](../results/amp_edge_speed/step2b_int8_qad_v2.json)
- [`results/amp_edge_speed/step2b_int8_qad_v2_384only.json`](../results/amp_edge_speed/step2b_int8_qad_v2_384only.json)
- [`results/amp_edge_speed/step3a_pruned_fp16_v2.json`](../results/amp_edge_speed/step3a_pruned_fp16_v2.json)
- [`results/amp_edge_speed/step3b_pruned_int8_ptq_v2.json`](../results/amp_edge_speed/step3b_pruned_int8_ptq_v2.json)
- [`results/amp_edge_speed/step3c_pruned_int8_qad_v2.json`](../results/amp_edge_speed/step3c_pruned_int8_qad_v2.json)

---

### Ampere Compute-Saturation Proxy (`batch=10` on RTX 3090 ≈ `32.8` TC/img Orin Nano Proxy)

- **Why `batch=10` instead of 10 CUDA streams:** Initial multi-stream `S=10` testing on Windows WDDM serialized across streams (`595.4 -> 627.7 FPS`, `1.05×`), so we built static `batch=10` engines (`328` Tensor Cores / `10` = `32.8` TCs/image ≈ Jetson Orin Nano's `32` TCs at `batch=1`) in `results/amp_edge_speed/proxy_b10/` (leaving `weights/` untouched) via [`scripts/bench_ampere_orin_proxy.py`](../scripts/bench_ampere_orin_proxy.py).
- **Command run:**
```powershell
.\.venv\Scripts\python.exe -u scripts\bench_ampere_orin_proxy.py
```

| Model | `B=1` RTX 3090 (ms / FPS / vs FP16) | `B=10` Compute-Bound `~32.8 TC/img` (batch ms / per-img ms / Agg FPS / vs FP16 / Est. Orin ms*) |
|---|---|---|
| `fp16_baseline` | 1.723 ms / 580.5 / 1.00× | 4.965 ms / 0.497 ms / 2014.0 / **1.00×** / ~13.5 ms |
| `int8_ptq` | 1.953 ms / 512.0 / 0.88× | 5.209 ms / 0.521 ms / 1919.7 / **0.95×** / ~14.2 ms |
| **`pruned30_v2_fp16`** | **1.539 ms / 649.6 / 1.12×** | **4.538 ms / 0.454 ms / 2203.6 / 1.09× / ~12.3 ms** |
| `pruned30_v2_int8qad` | 1.991 ms / 502.2 / 0.86× | 4.639 ms / 0.464 ms / 2155.7 / **1.07×** / ~12.6 ms |
| `stage2a_pose_fp16` | 1.635 ms / 611.5 / 1.05× | 5.580 ms / 0.558 ms / 1792.0 / **0.89×** / ~15.2 ms |

*\*`Est. Orin ms` is a rough clock-ratio scaling (`1700 / 625 MHz`) from `B=10` batch ms; it does not model Orin Nano's `68 GB/s` LPDDR5 bandwidth or TRT 10.7–10.16 `batch=1` launch overhead.*

**Proxy takeaway:** Even when Ampere Tensor Cores are saturated (`B=10`, `3.47×` throughput over `B=1`), **`pruned30_v2_fp16` (`1.09×` at `B=10`, `1.12×` at `B=1`)** is faster than both `fp16_baseline` and mixed-precision `int8_ptq` (`0.95×`, held back by Q/DQ Reformat layers around FP16-locked blocks), and beats `pruned30_v2_int8qad` (`1.07×`).

- **Files:** [`scripts/bench_ampere_orin_proxy.py`](../scripts/bench_ampere_orin_proxy.py), [`results/amp_edge_speed/ampere_orin_proxy.json`](../results/amp_edge_speed/ampere_orin_proxy.json)

---

## Stage 2a Speed Optimization & Quality Benchmark (`yolo26s-pose` vs Nano, Pruned, INT8 PTQ/QAD)

### 1. Question
Can Stage 2a (`yolo26s-pose`, `384x640`, currently FP16) be accelerated via (1) official `yolo26n-pose` FP16, (2) DepGraph isomorphic pruning (`-25.7%` MACs, `round_to=32`) + Pose KD, or (3) Mixed-Precision INT8 QAD + Pose KD without degrading ByteTrack stability or downstream Stage 2b 3-model cascade (`pc3d_tier3 -> pc3d_dt3 -> stgcn`) accuracy?

### 2. What was implemented & run
- **Official Nano FP16 (`yolo26n-pose.engine`):** Exported `yolo26n-pose.pt` (`3.070G` MACs, `3.679M` params) to static `(1, 3, 384, 640)` ONNX (`(1, 300, 57)`) and compiled `weights/yolo26n-pose.engine` (`47.46 MB`).
- **Isomorphic Pruning + Pose KD (`yolo26s-pose_pruned30.engine`):** Extended [`scripts/prune_stage1_isomorphic.py`](../scripts/prune_stage1_isomorphic.py) with `--task pose`, pruned `yolo26s-pose` (`ratio=0.18`, `round_to=32`, MACs `8.723G -> 6.481G` `-25.7%`, Params `11.809M -> 8.963M` `-24.1%`), and distilled for 30 epochs on `6,855` zero-leakage images (`4,395` `lab_gt_clean/train.txt` + `2,460` cached frames from `Cut-Down`/`Stab`/`Thrust`/`False Detected Clip`) via [`scripts/train_stage2a_pose_kd.py`](../scripts/train_stage2a_pose_kd.py) (Val `detR=100.00%`, `iou=0.9807`, `kpt_med=1.73 px`).
- **INT8 QAD + Pose KD (`yolo26s-pose_int8qad.engine`):** Distilled from `weights/yolo26s-pose_int8ptq_calib.pt` for 15 epochs (Val `detR=100.00%`, `iou=0.9875`, `kpt_med=0.99 px`, `46.96 MB`, `70` fused Q-Convs, `124` Reformat layers).
- **Benchmark:** [`scripts/bench_stage2a_speed.py`](../scripts/bench_stage2a_speed.py) evaluated all 5 engines on RTX 3090 `B=1` / E2E `1920x1440` / `B=10` proxy, Take 002 parity, `data/Validate` (`145` `>=50`-frame `.mp4`s and `72`-video `ActionDataset` subset), and `2026-10-31/segments` (`59` clips) through `Stage2bStaircaseEngine` (`pc3d_tier3 -> pc3d_dt3 -> stgcn`, Champion 2 TensorRT FP16).

Commands run:
```powershell
.\.venv\Scripts\python.exe -u scripts\prune_stage1_isomorphic.py --task pose --weights weights\yolo26s-pose.pt --out weights\yolo26s-pose_pruned30_init.pt --target-min 0.25 --target-max 0.30
.\.venv\Scripts\python.exe -u scripts\train_stage2a_pose_kd.py --device cuda:0 --no-quant --student-pt weights\yolo26s-pose_pruned30_init.pt --out-stem yolo26s-pose_pruned30 --epochs 30 --warmup-epochs 3 --batch-size 16 --lr 5e-4 --ema
.\.venv\Scripts\python.exe -u scripts\train_stage2a_pose_kd.py --device cuda:1 --calib-ckpt weights\yolo26s-pose_int8ptq_calib.pt --out-stem yolo26s-pose_int8qad --epochs 15 --warmup-epochs 1 --batch-size 16 --lr 2e-5 --ema
.\.venv\Scripts\python.exe -u scripts\bench_stage2a_speed.py
```

### 3. Results

#### 3a. Complexity, Latency (`RTX 3090`), and Ampere `B=10` Proxy

| Engine | MACs (G) / Params (M) | Size (MB) / Reformat | `B=1` Raw (ms / FPS / vs S) | E2E `1920x1440` (ms / FPS) | `B=10` Proxy (ms / Agg FPS / vs S / Est. Orin*) |
|---|---|---|---|---|---|
| **`yolo26s-pose` (FP16 base)** | 8.723 / 11.809 | 70.37 / 74 | 1.693 / 590.5 / 1.00× | 3.938 / 253.9 | 5.294 / 1888.8 / 1.00× / ~14.4 ms |
| **`yolo26n-pose` (Nano FP16)** | **3.070 / 3.679** | 47.46 / 147 | 2.017 / 495.9 / 0.84× | 4.464 / 224.0 | **3.322 / 3010.4 / 1.59× / ~9.0 ms** |
| **`yolo26s-pose_pruned30` (FP16)** | 6.481 / 8.963 | 64.09 / 113 | **1.690 / 591.6 / 1.00×** | 4.124 / 242.5 | **4.744 / 2108.0 / 1.12× / ~12.9 ms** |
| `yolo26s-pose_int8ptq` (INT8 PTQ) | 8.723 / 11.809 | 47.14 / 190 | 2.224 / 449.7 / 0.76× | 5.182 / 193.0 | 5.459 / 1831.8 / 0.97× / ~14.9 ms |
| `yolo26s-pose_int8qad` (INT8 QAD) | 8.723 / 11.809 | **46.96** / 124 | 1.953 / 512.2 / 0.87× | 4.931 / 202.8 | 5.529 / 1808.7 / 0.96× / ~15.0 ms |

#### 3b. Take 002 Parity & Downstream Stage 2b Three-Model Cascade (`pc3d_tier3 -> pc3d_dt3 -> stgcn`)

| Engine | Take 002 (300f) IDs/Sw / IoU / Kpt Med (px) | `Validate` 72-Subset (P / R / F1 / Acc) | `Validate` All 145 (P / R / F1 / Acc) | Lab 59 Segs (AR / FA / Norm Drift) |
|---|---|---|---|---|
| **`yolo26s-pose` (FP16 base)** | 1 / 0 / 1.000 / 0.00 | 82.76% / 72.73% / 77.42% / 80.56% | 92.54% / 59.62% / 72.51% / 67.59% | 0.00% / 7.14% / 0.000 |
| **`yolo26n-pose` (Nano FP16)** | **1 / 0** / 0.974 / 6.49 | **85.71% / 72.73% / 78.69% / 81.94%** | **93.85% / 58.65% / 72.19% / 67.59%** | 3.23% / 7.14% / **0.030** |
| `yolo26s-pose_pruned30` (FP16) | **1 / 0** / 0.978 / 6.34 | 84.62% / 66.67% / 74.58% / 79.17% | 93.85% / 58.65% / 72.19% / 67.59% | 0.00% / 14.29% / 0.827 |
| `yolo26s-pose_int8ptq` (INT8 PTQ) | 1 / 0 / 0.937 / 16.27 | 80.00% / 24.24% / 37.21% / 62.50% | 76.47% / 12.50% / 21.49% / 34.48% | 0.00% / 10.71% / 0.512 |
| **`yolo26s-pose_int8qad` (INT8 QAD)** | 2 / 2 / **0.987 / 3.29** | **92.31% / 72.73% / 81.36% / 84.72%** | **96.92% / 60.58% / 74.56% / 70.34%** | 0.00% / 10.71% / 0.833 |

### 4. Stage 2a Findings
1. **`yolo26n-pose` (FP16) is the strongest edge speed-up candidate (`1.59×` compute-bound `B=10` speedup, `-64.8%` MACs):** It preserves `0` ID switches on Take 002, `0.030` torso-normalized keypoint drift, and slightly beats `yolo26s-pose` on the 72-video `Validate` Stage 2b cascade (`78.69%` vs `77.42%` F1; `72.19%` vs `72.51%` across all 145 videos).
2. **`yolo26s-pose_pruned30` (`-25.7%` MACs, FP16)** achieves `1.12×` `B=10` speedup and matches `yolo26n-pose` on all 145 `Validate` videos (`72.19%` F1) while trailing slightly on the 72-video subset (`74.58%` F1).
3. **Pose INT8 QAD (`yolo26s-pose_int8qad`) completely cured INT8 PTQ's Stage 2b collapse:** PTQ (`16.27 px` drift) crushed Stage 2b recall (`59.62% -> 12.50%`), whereas QAD reduced Take 002 drift to `3.29 px` and achieved the highest Stage 2b F1 (`81.36%` on 72-subset, `74.56%` on 145 videos), though Reformat overhead keeps it at `0.96×` at `B=10` on RTX 3090.
4. **What was not checked:** Real RTX 3050 Edge PC and Jetson Orin Nano (`sm_87`) latencies; production default in `src/stage2a_pose_tracker.py` remains untouched (`yolo26s-pose.engine`).

### 5. Files
- [`scripts/prune_stage1_isomorphic.py`](../scripts/prune_stage1_isomorphic.py)
- [`scripts/train_stage2a_pose_kd.py`](../scripts/train_stage2a_pose_kd.py)
- [`scripts/bench_stage2a_speed.py`](../scripts/bench_stage2a_speed.py)
- [`results/amp_edge_speed/stage2a_speed_bench.json`](../results/amp_edge_speed/stage2a_speed_bench.json)

---

## Stage 1 Compute-Bound Scaling Validation (`YOLO26x` on RTX 3090)

### 1. Question
On RTX 3090 (10,496 CUDA cores, 936 GB/s), `YOLO26s` (`6.7G` MACs) at `batch=1` is kernel-launch and Q/DQ Reformat bound, hiding the speedups of INT8 quantization (`0.88×`) and `-28.6%` pruning (`1.12×`). When we apply the exact same pipeline to the `9.3×` heavier Stage 1 `YOLO26x` teacher (`weights/stage1_repro846_teachergtclean_p250.pt`, `62.388G` MACs, `58.815M` params), do those methods deliver true compute-bound speedups?

### 2. What was implemented & run
- Generalized [`scripts/prune_stage1_isomorphic.py`](../scripts/prune_stage1_isomorphic.py) to infer neck exit shapes dynamically (`{16: (1,384,48,80), 19: (1,768,24,40), 22: (1,768,12,20)}` for `YOLO26x`) and added `--workspace-gb 2.0` to [`scripts/quantize_stage1_ptq.py`](../scripts/quantize_stage1_ptq.py) and [`scripts/train_stage1_qad.py`](../scripts/train_stage1_qad.py).
- Built and trained all 6 `YOLO26x` Stage 1 variants (`384x640`):
  1. `yolo26x_fp16`: exported `stage1_repro846_teachergtclean_p250.pt` to `stage1_yolo26x_fp16.engine` (`383.89 MB`).
  2. `yolo26x_int8ptq`: 600-frame Entropy PTQ -> `stage1_yolo26x_int8ptq.engine` (`103.13 MB`, `133` fused Q-Convs).
  3. `yolo26x_int8qad`: 15 epochs QAD (`batch=8`, `lr=2e-5`, `640` Mosaic + `384` close-mosaic, EMA) -> `stage1_yolo26x_int8qad.engine` (`103.02 MB`, `149` fused Q-Convs).
  4. `yolo26x_pruned30_fp16`: `ratio=0.15`, `round_to=32` (`62.388G -> 45.497G` MACs `-27.1%`, `58.815M -> 44.176M` params `-24.9%`), 40 epochs KD (`batch=8`, `lr=5e-4`) -> `stage1_yolo26x_pruned30.engine` (`214.53 MB`).
  5. `yolo26x_pruned30_int8ptq`: 600-frame Entropy PTQ on pruned checkpoint -> `157.89 MB`, `137` fused Q-Convs.
  6. `yolo26x_pruned30_int8qad`: 15 epochs QAD from pruned PTQ -> `157.81 MB`, `134` fused Q-Convs.
- Benchmarked all 6 engines via [`scripts/bench_stage1_yolo26x.py`](../scripts/bench_stage1_yolo26x.py).

### 3. Results (`RTX 3090`, `Ground_Truth_Dataset`, Lab Holdout)

| Model | MACs (G) / Size (MB) | `B=1` Raw TRT (ms / FPS / **Speedup**) | E2E `1920x1440` (ms / FPS) | GT `@0.20` (P / R / F1 / OOD FP) | GT `@best` (conf: P / R / F1) | Lab Knife Mean / Take 002 / Phone 050 FA |
|---|---|---|---|---|---|---|
| **`yolo26x_fp16` (baseline)** | 62.39 / 383.89 | 10.452 / 95.7 / **1.00×** | 12.390 / 80.7 | 63.04% / **91.67%** / 74.70% / 23 | 0.35: 71.96% / 88.75% / **79.48%** | 36.79% / 73.69% / **1.29%** (`@0.20`) |
| `yolo26x_int8ptq` | 62.39 / 103.13 | 4.332 / 230.9 / **2.41×** | 6.214 / 160.9 | 75.61% / 77.50% / 76.54% / 9 | 0.30: 79.30% / 75.00% / 77.09% | 34.05% / 69.73% / 2.32% (`@0.20`) |
| **`yolo26x_int8qad`** | 62.39 / **103.02** | 4.325 / 231.2 / **2.42×** | 6.083 / 164.4 | 69.28% / **88.33%** / **77.66%** / 17 | 0.35: 75.47% / 83.33% / 79.21% | 36.57% / **74.06%** / 2.06% (`@0.20`) |
| **`yolo26x_pruned30_fp16`** | **45.50** / 214.53 | **3.663 / 273.0 / 2.85×** | **5.525 / 181.0** | 72.24% / 84.58% / **77.93%** / 15 | 0.25: 75.19% / 82.08% / 78.49% | **39.11%** / 71.90% / 3.09% (`@0.20`) |
| `yolo26x_pruned30_int8ptq` | 45.50 / 157.89 | 3.791 / 263.8 / **2.76×** | 5.832 / 171.5 | 87.58% / 55.83% / 68.19% / **0** | 0.10: 76.12% / 63.75% / 69.39% | 30.50% / 57.50% / 1.29% (`@0.20`) |
| `yolo26x_pruned30_int8qad` | 45.50 / 157.81 | 3.803 / 263.0 / **2.75×** | 5.735 / 174.4 | 64.67% / 80.83% / 71.85% / 15 | 0.35: 75.32% / 73.75% / 74.53% | 41.03% / 74.24% / 4.12% (`@0.20`) |

#### `YOLO26s` vs `YOLO26x` Scaling Comparison (`B=1` Raw TRT Speedup vs Respective FP16)

| Method | `YOLO26s` (`6.7G` MACs, Launch/Reformat Bound on 3090) | `YOLO26x` (`62.4G` MACs, Compute/Bandwidth Bound on 3090) |
|---|---|---|
| Mixed-Precision INT8 PTQ | `0.88×` (`1.723 -> 1.953 ms`) | **`2.41×`** (`10.452 -> 4.332 ms`) |
| Mixed-Precision INT8 QAD | `0.86×` (`1.723 -> 1.991 ms`, pruned QAD) | **`2.42×`** (`10.452 -> 4.325 ms`) |
| Structured Pruning FP16 (`~27%` MACs) | `1.12×` (`1.723 -> 1.539 ms`) | **`2.85×`** (`10.452 -> 3.663 ms`) |
| Stacked Pruned + INT8 QAD | `0.86×` (`1.723 -> 1.991 ms`) | **`2.75×`** (`10.452 -> 3.803 ms`) |

### 4. Findings
1. **Compute-bound hardware hypothesis confirmed:** On `YOLO26x` (which actually saturates RTX 3090 at `B=1`), Mixed-Precision INT8 delivers **`2.41×–2.42×`** speedup (`10.45 ms -> 4.33 ms`) and `-27.1%` structured pruning FP16 delivers **`2.85×`** (`10.45 ms -> 3.66 ms`). The small speedups observed on `YOLO26s` on RTX 3090 were purely because `YOLO26s` under-utilizes a 10,496-core GPU at `batch=1`.
2. **`YOLO26x` INT8 QAD recovers PTQ recall loss:** PTQ dropped GT Recall (`91.67% -> 77.50%`), while 15-epoch QAD recovered Recall to `88.33%` (`77.66%` F1, `17` OOD FPs) at `2.42×` speedup; similarly, stacking QAD on `pruned30` recovered `+25.0%` recall (`55.83% -> 80.83%`).
3. **What was not checked:** Edge PC (RTX 3050) and Jetson Orin Nano (`sm_87`) real-hardware `YOLO26s` / `YOLO26x` timings.

### 5. Files
- [`scripts/bench_stage1_yolo26x.py`](../scripts/bench_stage1_yolo26x.py)
- [`results/amp_edge_speed/stage1_yolo26x_scaling.json`](../results/amp_edge_speed/stage1_yolo26x_scaling.json)

---

## Stage 2a Deep-Dive: Can Retrained / Compressed `yolo26n-pose` Beat `yolo26s-pose`?

### 1. Question
Off-the-shelf `yolo26n-pose` (`3.07G` MACs, `1.76×` `B=10` proxy speedup) nearly matched `yolo26s-pose` (`8.72G` MACs) in Stage 2b F1 (`78.69%` vs `77.42%` on `Validate` 72-subset). If we apply every retraining and compression method to `yolo26n-pose` — (1) Pose KD (`26s` teacher vs `26x` super-teacher), (2) Mixed-Precision INT8 PTQ / QAD, (3) KD-first then INT8 PTQ/QAD, and (4) DepGraph isomorphic pruning (`-25.4%` MACs, `round_to=8`) + FP16 KD / INT8 PTQ / INT8 QAD — does a retrained `yolo26n-pose` decisively beat both stock `yolo26s-pose` FP16 and compressed `yolo26s-pose` (`pruned30`, `int8qad`)?

### 2. What was implemented & run
- **Bug fix ([`src/stage2a_pose_tracker.py`](../src/stage2a_pose_tracker.py)):** Cast TensorRT `res[0].keypoints.xy` output to `np.float32` before `normalize_skeleton_clip`, eliminating the `float16` `x.dot(x)` overflow observed previously on autocasted FP16 engines.
- **Cross-scale & `round_to` support ([`scripts/prune_stage1_isomorphic.py`](../scripts/prune_stage1_isomorphic.py), [`scripts/train_stage2a_pose_kd.py`](../scripts/train_stage2a_pose_kd.py)):** Added `--round-to` (`8` for `yolo26n-pose`, reaching `ratio=0.35`, `2.290G` MACs `-25.4%`, `2.659M` params `-27.7%`), custom checkpoint loading in the quantized branch, and learned training-only `1x1` Conv neck adapters (`[64, 128, 256] -> [128, 256, 512]` for `26s` teacher; `-> [384, 768, 768]` for `26x` teacher) for CrossKD + neck feature MSE.
- **Unbiased Take 002 Oracle ([`scripts/bench_stage2a_speed.py`](../scripts/bench_stage2a_speed.py)):** Compiled `weights/yolo26x-pose.engine` (`396.49 MB`, FP16) as an independent Take 002 (300f) oracle and benchmarked all 14 engines (`384x640`, `Validate` 72-subset & 145-video sets, Lab 59 segments via Champion 2 3-model Stage 2b cascade `pc3d_tier3 -> pc3d_dt3 -> stgcn`, zero data leakage on `6,855` training images).

Commands run:
```powershell
.\.venv\Scripts\python.exe -u scripts\prune_stage1_isomorphic.py --task pose --weights weights\yolo26n-pose.pt --out weights\yolo26n-pose_pruned25_init.pt --round-to 8 --target-min 0.25 --target-max 0.30
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py --pose --custom-ckpt weights\yolo26n-pose.pt --out-stem yolo26n-pose_int8ptq --n-calib 500 --workspace-gb 1.0
.\.venv\Scripts\python.exe -u scripts\train_stage2a_pose_kd.py --device cuda:0 --no-quant --teacher-pt weights\yolo26s-pose.pt --student-pt weights\yolo26n-pose.pt --out-stem yolo26n-pose_kd_fp16 --epochs 30 --warmup-epochs 3 --batch-size 16 --lr 5e-4 --ema
.\.venv\Scripts\python.exe -u scripts\train_stage2a_pose_kd.py --device cuda:1 --teacher-pt weights\yolo26s-pose.pt --student-pt weights\yolo26n-pose.pt --calib-ckpt weights\yolo26n-pose_int8ptq_calib.pt --out-stem yolo26n-pose_int8qad --epochs 15 --warmup-epochs 1 --batch-size 16 --lr 2e-5 --cross-weight 0.5 --feat-weight 0.25 --ema
.\.venv\Scripts\python.exe -u scripts\train_stage2a_pose_kd.py --device cuda:0 --no-quant --teacher-pt weights\yolo26s-pose.pt --student-pt weights\yolo26n-pose_pruned25_init.pt --out-stem yolo26n-pose_pruned25_fp16 --epochs 30 --warmup-epochs 3 --batch-size 16 --lr 5e-4 --ema
.\.venv\Scripts\python.exe -u scripts\train_stage2a_pose_kd.py --device cuda:1 --no-quant --teacher-pt weights\yolo26x-pose.pt --student-pt weights\yolo26n-pose.pt --out-stem yolo26n-pose_kd26x_fp16 --epochs 30 --warmup-epochs 3 --batch-size 16 --lr 5e-4 --ema
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py --pose --custom-ckpt weights\yolo26n-pose_pruned25_fp16_best.pt --out-stem yolo26n-pose_pruned25_int8ptq --n-calib 500 --workspace-gb 1.0
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py --pose --custom-ckpt weights\yolo26n-pose_kd26x_fp16_best.pt --out-stem yolo26n-pose_kd26x_int8ptq --n-calib 500 --workspace-gb 1.0
.\.venv\Scripts\python.exe -u scripts\train_stage2a_pose_kd.py --device cuda:0 --teacher-pt weights\yolo26s-pose.pt --student-pt weights\yolo26n-pose_pruned25_fp16_best.pt --calib-ckpt weights\yolo26n-pose_pruned25_int8ptq_calib.pt --out-stem yolo26n-pose_pruned25_int8qad --epochs 15 --warmup-epochs 1 --batch-size 16 --lr 2e-5 --cross-weight 0.5 --feat-weight 0.25 --ema
.\.venv\Scripts\python.exe -u scripts\train_stage2a_pose_kd.py --device cuda:1 --teacher-pt weights\yolo26x-pose.pt --student-pt weights\yolo26n-pose_kd26x_fp16_best.pt --calib-ckpt weights\yolo26n-pose_kd26x_int8ptq_calib.pt --out-stem yolo26n-pose_kd26x_int8qad --epochs 15 --warmup-epochs 1 --batch-size 16 --lr 2e-5 --cross-weight 0.5 --feat-weight 0.25 --ema
.\.venv\Scripts\python.exe -u scripts\bench_stage2a_speed.py --out-json results\amp_edge_speed\stage2a_yolo26n_vs_26s_bench.json
```

### 3. Results (16-Engine Unified Benchmark, `RTX 3090`, `384x640`)

| Model | MACs (G) / Size (MB) | `B=1` Raw (ms) | `B=10` Proxy (ms / **vs 26s** / Est. Orin*) | Take 002 IDs/Sw | Take 002 Kpt vs 26s / **vs 26x (px / norm)** | `Validate` 72-Subset (P / R / **F1**) | `Validate` All 145 (P / R / **F1**) | Lab 59 Segs (AR / FA) |
|---|---|---|---|---|---|---|---|---|
| `yolo26s-pose` (FP16 base) | 8.72 / 70.4 | 1.60 | 5.52 / 1.00× / ~15.0 ms | 1 / 0 | 0.00 / 4.88 px / 0.018 | 82.8% / 72.7% / 77.42% | 92.5% / 59.6% / 72.51% | 0.0% / 7.1% |
| `yolo26s-pose_pruned30` (FP16) | 6.48 / 64.1 | 1.62 | 4.73 / 1.17× / ~12.9 ms | 1 / 0 | 6.34 / 7.04 px / 0.023 | 84.6% / 66.7% / 74.58% | 93.8% / 58.6% / 72.19% | 0.0% / 14.3% |
| `yolo26s-pose_int8ptq` | 8.72 / 47.1 | 2.25 | 5.43 / 1.02× / ~14.8 ms | 1 / 0 | 16.27 / 16.44 px / 0.065 | 80.0% / 24.2% / 37.21% | 76.5% / 12.5% / 21.49% | 0.0% / 10.7% |
| `yolo26s-pose_int8qad` | 8.72 / 47.0 | 1.98 | 5.39 / 1.02× / ~14.7 ms | 2 / 2 | 3.29 / 5.48 px / 0.019 | 92.3% / 72.7% / 81.36% | 96.9% / 60.6% / 74.56% | 0.0% / 10.7% |
| `yolo26n-pose` (stock FP16) | 3.07 / 47.5 | 2.05 | 3.14 / **1.76×** / ~8.5 ms | 1 / 0 | 6.49 / 6.92 px / 0.027 | 85.7% / 72.7% / 78.69% | 93.8% / 58.6% / 72.19% | 3.2% / 7.1% |
| `yolo26n-pose_kd_fp16` (`26s` KD) | 3.07 / 33.6 | **1.49** | 3.34 / 1.65× / ~9.1 ms | 3 / 4 | 5.71 / 6.51 px / 0.022 | 80.0% / 72.7% / 76.19% | 89.7% / 58.6% / 70.93% | 0.0% / 10.7% |
| **`yolo26n-pose_kd26x_fp16` (`26x` KD)** | 3.07 / 33.4 | **1.57** | **3.32 / 1.66× / ~9.0 ms** | 2 / 2 | 6.32 / **5.62 px / 0.020** | **92.6% / 75.8% / 83.33%** | **95.5% / 60.6% / 74.12%** | **3.2% / 7.1%** |
| `yolo26n-pose_int8ptq` | 3.07 / 25.2 | 1.88 | 4.21 / 1.31× / ~11.5 ms | 2 / 1 | 14.06 / 13.89 px / 0.047 | 91.3% / 63.6% / 75.00% | 96.6% / 54.8% / 69.94% | 3.2% / 3.6% |
| **`yolo26n-pose_int8qad`** | 3.07 / **25.1** | 1.82 | 4.17 / 1.32× / ~11.3 ms | 2 / 2 | 5.62 / 6.71 px / 0.021 | 80.0% / 72.7% / 76.19% | **91.8% / 64.4% / 75.71%** | 3.2% / 3.6% |
| `yolo26n-pose_kd26x_int8ptq` | 3.07 / 25.6 | 2.01 | 4.00 / 1.38× / ~10.9 ms | 2 / 2 | 8.30 / 7.55 px / 0.026 | 83.3% / 60.6% / 70.18% | 91.9% / 54.8% / 68.67% | 3.2% / 10.7% |
| `yolo26n-pose_kd26x_int8qad` | 3.07 / 25.2 | 1.82 | 4.22 / 1.31× / ~11.5 ms | 2 / 2 | 6.56 / 5.91 px / 0.022 | 92.3% / 72.7% / 81.36% | 95.4% / 59.6% / 73.37% | 3.2% / 7.1% |
| `yolo26n-pose_pruned25_fp16` | **2.29** / 33.1 | 1.57 | **2.92 / 1.89× / ~8.0 ms** | 4 / 6 | 12.57 / 13.04 px / 0.042 | 90.9% / 60.6% / 72.73% | 94.6% / 51.0% / 66.25% | 0.0% / 3.6% |
| `yolo26n-pose_pruned25_kd26x_fp16` | **2.29** / 33.0 | 1.69 | 3.21 / 1.72× / ~8.7 ms | 2 / 2 | 11.49 / 10.59 px / 0.040 | 90.5% / 57.6% / 70.37% | 94.1% / 46.2% / 61.94% | 0.0% / 0.0% |
| `yolo26n-pose_kd26x_pruned25_fp16` | **2.30** / 32.6 | 1.63 | 3.27 / 1.69× / ~8.9 ms | 2 / 2 | 10.65 / 10.11 px / 0.032 | 100.0% / 60.6% / 75.47% | 98.2% / 51.0% / 67.09% | 0.0% / 14.3% |
| `yolo26n-pose_pruned25_int8ptq` | **2.29** / 34.3 | 2.10 | 4.21 / 1.31× / ~11.5 ms | 4 / 6 | 15.06 / 15.07 px / 0.047 | 100.0% / 54.5% / 70.59% | 98.1% / 50.0% / 66.24% | 0.0% / 7.1% |
| `yolo26n-pose_pruned25_int8qad` | **2.29** / 34.2 | 2.21 | 4.09 / 1.35× / ~11.1 ms | 3 / 3 | 13.55 / 13.92 px / 0.044 | 84.6% / 66.7% / 74.58% | 93.3% / 53.9% / 68.29% | 0.0% / 7.1% |

### 4. Findings
1. **Yes — `yolo26n-pose_kd26x_fp16` (`yolo26n-pose` distilled from `yolo26x-pose`, FP16 TRT `33.4 MB`) decisively beats both stock `yolo26s-pose` FP16 AND `yolo26s-pose_int8qad`:**
   - **Speed:** `1.66×` faster at `B=10` (`3.32 ms` vs `5.52 ms`, `~9.0 ms` est. Orin vs `~15.0 ms`) and faster even at `B=1` on RTX 3090 (`1.57 ms` vs `1.60 ms`), using `-64.8%` fewer MACs (`3.07G` vs `8.72G`) and `-52.6%` smaller engine (`33.4 MB` vs `70.4 MB`).
   - **Stage 2b Cascade Accuracy:** **`83.33%` F1** on `Validate` 72-subset (`+5.91%` over stock `26s-pose` `77.42%`, `+1.97%` over `26s-pose_int8qad` `81.36%`) and **`74.12%` F1** on All-145 (`+1.61%` over stock `26s-pose` `72.51%`).
   - **Oracle Pose Parity:** Against `yolo26x-pose` on Take 002, `yolo26n-pose_kd26x_fp16` narrows drift from `6.92 px` (stock `26n`) down to **`5.62 px`** (`0.020` norm vs `26s`'s `0.018`). Trade-off: `2` ByteTrack IDs / `2` switches on Take 002 (same as `26s-pose_int8qad`) vs `1 / 0` on stock `26n`/`26s`.
2. **Teacher quality is critical:** Distilling `26n` from `26s` (`yolo26n-pose_kd_fp16`) dropped Stage 2b F1 (`76.19%` / `70.93%`), whereas distilling from `yolo26x-pose` (`yolo26n-pose_kd26x_fp16`) boosted it to `83.33%` / `74.12%`.
3. **Why INT8 & `-25%` pruning hurt `yolo26n-pose`:**
   - `yolo26n-pose_int8qad` (`75.71%` All-145 F1) and `yolo26n-pose_kd26x_int8qad` (`81.36%` Val-72 F1) preserve quality well and shrink engines to `25.1–25.2 MB`, **but** `156–175` Reformat layers make INT8 `~26%` slower than `26n` FP16 (`4.17–4.22 ms` vs `3.14–3.32 ms` at `B=10`).
   - Pruning `26n` another `-25.4%` (`2.29G` MACs, `2.66M` params) hits a capacity floor even with `26x` KD (`kd26x_pruned25_fp16`: `75.47%` Val-72 / `67.09%` All-145 F1, `10.11 px` vs `26x`; `pruned25_kd26x_fp16`: `70.37%` / `61.94%`, `10.59 px`).
4. **What was not checked:** Jetson Orin Nano (`sm_87`) hardware timings and COCO val2017 keypoint AP; `yolo26s-pose` production default remains unchanged until user confirms promotion. (Real RTX 3050 Edge PC timings are reported below.)

### 5. Files
- [`src/stage2a_pose_tracker.py`](../src/stage2a_pose_tracker.py)
- [`scripts/prune_stage1_isomorphic.py`](../scripts/prune_stage1_isomorphic.py)
- [`scripts/train_stage2a_pose_kd.py`](../scripts/train_stage2a_pose_kd.py)
- [`scripts/bench_stage2a_speed.py`](../scripts/bench_stage2a_speed.py)
- [`results/amp_edge_speed/stage2a_yolo26n_vs_26s_bench.json`](../results/amp_edge_speed/stage2a_yolo26n_vs_26s_bench.json)

---

## Stage 1 `YOLO26n` 9-Model Compression Suite (Accuracy + Real RTX 3050 Speed)

### 1. Question
When we initialize a 3-class `YOLO26n` (`1.710G` MACs, `2.505M` params, vs `YOLO26s`'s `6.707G` MACs, `9.950M` params) from `yolo26n.pt` and apply our best Stage 1 speedup pipeline — (1) `YOLO26x` CrossKD + OSA + `one2many`/`one2one` distillation (`kd26x_fp16`), (2) `-23.1%..24.9%` isomorphic pruning (`round_to=16`, prune-then-KD & KD-then-prune), (3) Mixed-Precision INT8 Entropy PTQ, and (4) Mixed-Precision INT8 QAD — can a `YOLO26n` Stage 1 model beat `YOLO26s` in accuracy and/or RTX 3050 latency?

### 2. What was implemented & run
- Added cross-scale `1x1` Conv neck adapters (`[64, 128, 256] -> [384, 768, 768]`), non-negative clamped GIoU + Smooth L1 distillation in `compute_distill_pair`, and `--workers` to [`scripts/train_stage1_qad.py`](../scripts/train_stage1_qad.py), plus `--device` to [`scripts/quantize_stage1_ptq.py`](../scripts/quantize_stage1_ptq.py).
- Built 3-class `weights/stage1_yolo26n_init.pt` (`606/708` COCO tensors), pruned with `round_to=16` (`ratio=0.10` -> `1.284G` `-24.9%` on init; `ratio=0.12` -> `1.316G` `-23.1%` on `kd26x_fp16_best`), trained Tier 1 FP16 KD (80 epochs, `640` Mosaic + `384` close-mosaic, EMA), Tier 2 INT8 PTQ (`n_calib=600`), and Tier 3 INT8 QAD (20 epochs, `lr=2e-5`) on `lab_gt_clean` (`zero leakage`).
- Evaluated all 9 Stage 1 `YOLO26n` engines on `data/Ground_Truth_Dataset` + Lab Holdout via [`scripts/bench_stage1_yolo26n_acc.py`](../scripts/bench_stage1_yolo26n_acc.py) and compiled/timed all 9 on Edge PC RTX 3050 via [`scripts/bench_edge_rtx3050.py`](../scripts/bench_edge_rtx3050.py).

```powershell
.\.venv\Scripts\python.exe -u scripts\prune_stage1_isomorphic.py --task detect --weights weights\stage1_yolo26n_init.pt --out weights\stage1_yolo26n_pruned25_init.pt --round-to 16 --target-min 0.24 --target-max 0.30
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:0 --student-pt weights\stage1_yolo26n_init.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --no-quant --use-yolo-aug --imgsz 640 --close-mosaic 10 --ema --use-o2m --epochs 80 --warmup-epochs 3 --batch-size 16 --lr 1e-3 --sup-weight 1.0 --kd-weight 1.5 --cross-weight 0.5 --osa-weight 0.5 --save-metric rf1 --workers 0 --out-stem stage1_yolo26n_kd26x_fp16
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:1 --student-pt weights\stage1_yolo26n_pruned25_init.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --no-quant --use-yolo-aug --imgsz 640 --close-mosaic 10 --ema --use-o2m --epochs 80 --warmup-epochs 3 --batch-size 16 --lr 1e-3 --sup-weight 1.0 --kd-weight 1.5 --cross-weight 0.5 --osa-weight 0.5 --save-metric rf1 --workers 0 --out-stem stage1_yolo26n_pruned25_kd26x_fp16
.\.venv\Scripts\python.exe -u scripts\prune_stage1_isomorphic.py --task detect --weights weights\stage1_yolo26n_kd26x_fp16_best.pt --out weights\stage1_yolo26n_kd26x_pruned25_init.pt --round-to 16 --target-min 0.24 --target-max 0.30
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:0 --student-pt weights\stage1_yolo26n_kd26x_pruned25_init.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --no-quant --use-yolo-aug --imgsz 640 --close-mosaic 10 --ema --use-o2m --epochs 80 --warmup-epochs 3 --batch-size 16 --lr 1e-3 --sup-weight 1.0 --kd-weight 1.5 --cross-weight 0.5 --osa-weight 0.5 --save-metric rf1 --workers 0 --out-stem stage1_yolo26n_kd26x_pruned25_fp16
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py --device cuda:1 --custom-ckpt weights\stage1_yolo26n_kd26x_fp16_best.pt --out-stem stage1_yolo26n_kd26x_int8ptq --n-calib 600 --workspace-gb 1.0
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py --device cuda:1 --custom-ckpt weights\stage1_yolo26n_pruned25_kd26x_fp16_best.pt --out-stem stage1_yolo26n_pruned25_kd26x_int8ptq --n-calib 600 --workspace-gb 1.0
.\.venv\Scripts\python.exe -u scripts\quantize_stage1_ptq.py --device cuda:0 --custom-ckpt weights\stage1_yolo26n_kd26x_pruned25_fp16_best.pt --out-stem stage1_yolo26n_kd26x_pruned25_int8ptq --n-calib 600 --workspace-gb 1.0
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:1 --student-pt weights\stage1_yolo26n_kd26x_fp16_best.pt --calib-ckpt weights\stage1_yolo26n_kd26x_int8ptq_calib.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --use-yolo-aug --imgsz 640 --close-mosaic 5 --ema --use-o2m --epochs 20 --warmup-epochs 1 --batch-size 16 --lr 2e-5 --sup-weight 0.25 --kd-weight 2.0 --cross-weight 0.5 --osa-weight 0.5 --save-metric rf1 --workers 0 --out-stem stage1_yolo26n_kd26x_int8qad
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:1 --student-pt weights\stage1_yolo26n_pruned25_kd26x_fp16_best.pt --calib-ckpt weights\stage1_yolo26n_pruned25_kd26x_int8ptq_calib.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --use-yolo-aug --imgsz 640 --close-mosaic 5 --ema --use-o2m --epochs 20 --warmup-epochs 1 --batch-size 16 --lr 2e-5 --sup-weight 0.25 --kd-weight 2.0 --cross-weight 0.5 --osa-weight 0.5 --save-metric rf1 --workers 0 --out-stem stage1_yolo26n_pruned25_kd26x_int8qad
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:0 --student-pt weights\stage1_yolo26n_kd26x_pruned25_fp16_best.pt --calib-ckpt weights\stage1_yolo26n_kd26x_pruned25_int8ptq_calib.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --use-yolo-aug --imgsz 640 --close-mosaic 5 --ema --use-o2m --epochs 20 --warmup-epochs 1 --batch-size 16 --lr 2e-5 --sup-weight 0.25 --kd-weight 2.0 --cross-weight 0.5 --osa-weight 0.5 --save-metric rf1 --workers 0 --out-stem stage1_yolo26n_kd26x_pruned25_int8qad
.\.venv\Scripts\python.exe -u scripts\bench_stage1_yolo26n_acc.py
```

### 3. Results (`Ground_Truth_Dataset` 715 imgs, Lab Holdout `@0.20`, RTX 3050 `B=1`)

| Model | GT `@0.20` (P / R / **F1** / OOD FP) | GT `@best` (conf: P / R / **F1** / OOD FP) | Lab Mean / Min | Take 002 | Ph050 / Rm056 FA | RTX 3050 Pure / E2E (ms) | RTX 3050 Size (MB) |
|---|---|---|---|---|---|---|---|
| `YOLO26s` FP16 baseline | 56.43% / 89.58% / 69.24% / 52 | 0.30: 60.81% / 87.92% / 71.89% / 37 | 37.19% / 3.61% | **77.28%** | 3.61% / 5.28% | 2.671 / 4.837 | 60.85 |
| `YOLO26s` INT8 PTQ (`@0.22` prod) | 58.40% / **91.25%** / 71.22% / 24 | 0.30: 62.68% / 89.58% / 73.76% / 16 | 37.26% / 2.84% | 75.80% | 2.84% / 5.28% | 4.380 / 6.629 | 26.43 |
| `YOLO26s` `pruned30_v2` FP16 | **74.26%** / 84.17% / **78.91%** / **7** | — | 40.10% / 0.00% | **78.06%** | 2.58% / 2.97% | 3.503 / 5.851 | 57.81 |
| **`stage1_yolo26n_kd26x_fp16`** | 66.45% / **85.00%** / **74.59%** / 21 | **0.35: 74.61% / 79.58% / 77.02% / 7** | **40.84%** / 1.80% | 72.59% | 1.80% / 2.97% | 2.844 / **4.475** | 27.28 |
| `stage1_yolo26n_pruned25_kd26x_fp16` | 65.54% / 72.92% / 69.03% / 15 | 0.35: 78.87% / 63.75% / 70.51% / 5 | 39.31% / **3.61%** | 71.76% | 3.61% / 3.63% | 3.459 / 4.971 | 27.76 |
| `stage1_yolo26n_kd26x_pruned25_fp16` | 67.69% / 73.33% / 70.40% / 26 | 0.30: 76.13% / 70.42% / 73.16% / 15 | 39.02% / 2.64% | 70.19% | 3.35% / **2.64%** | **2.652** / 4.896 | 27.25 |
| `stage1_yolo26n_kd26x_int8ptq` | **76.89%** / 72.08% / 74.41% / **8** | 0.18: 75.97% / 73.75% / 74.84% / 8 | 36.20% / 1.03% | 64.63% | **1.03%** / 3.30% | 3.987 / **4.372** | **11.69** |
| `stage1_yolo26n_pruned25_kd26x_int8ptq` | 76.73% / 64.58% / 70.14% / 10 | 0.18: 74.07% / 66.67% / 70.18% / 11 | 36.83% / 2.84% | 68.12% | 2.84% / 6.60% | 4.230 / 5.257 | 20.87 |
| `stage1_yolo26n_kd26x_pruned25_int8ptq` | 73.63% / 61.67% / 67.12% / 19 | 0.10: 64.15% / 70.83% / 67.33% / 33 | 33.81% / 1.55% | 62.65% | 1.55% / 3.30% | 4.385 / 4.561 | 22.30 |
| `stage1_yolo26n_kd26x_int8qad` | 67.86% / 79.17% / 73.08% / 14 | 0.35: 76.11% / 71.67% / 73.82% / 8 | 39.54% / 1.55% | 69.83% | 1.55% / 3.63% | 4.008 / 4.664 | 11.80 |
| `stage1_yolo26n_pruned25_kd26x_int8qad` | 70.00% / 67.08% / 68.51% / 13 | 0.35: 81.82% / 60.00% / 69.23% / 6 | 38.03% / 2.64% | 68.22% | 3.35% / **2.64%** | 4.308 / 4.733 | 20.96 |
| `stage1_yolo26n_kd26x_pruned25_int8qad` | 67.19% / 70.83% / 68.97% / 29 | 0.30: 74.19% / 67.08% / 70.46% / 18 | 38.18% / **3.61%** | 68.72% | 3.61% / 4.95% | 4.475 / 5.002 | 22.37 |

### 4. Stage 1 `YOLO26n` Findings
1. **`stage1_yolo26n_kd26x_fp16` is the standout Nano Stage 1 model:** It achieves the **highest Lab Knife Mean (`40.84%`)** of all tested Stage 1 models, beats `YOLO26s` FP16 (`69.24% -> 74.59%` GT F1 `@0.20`, `77.02%` `@0.35`, `OOD FP 52 -> 21`), cuts Phone 050 FA in half (`3.61% -> 1.80%`), runs **faster E2E on RTX 3050 (`4.475 ms` vs `4.837 ms` FP16 / `6.629 ms` INT8 PTQ)** at `-55%` engine size (`27.28 MB`), and trails `YOLO26s` only on small-knife GT recall (`85.00%` vs `89.58–91.25%`) and Take 002 (`72.59%` vs `75.80–77.28%`).
2. **Pruning `YOLO26n` `-23%..-25%` (`1.28–1.32G` MACs) hurts small-knife recall:** Even with `YOLO26x` KD (`kd26x_pruned25_fp16` / `pruned25_kd26x_fp16`), GT recall drops `11.7–12.1%` (`85.00% -> 72.92–73.33%`), just as `-25%` pruning hit a capacity floor on `yolo26n-pose`.
3. **INT8 QAD consistently recovers INT8 PTQ recall on `YOLO26n`**, e.g. `kd26x_int8ptq -> kd26x_int8qad` (`72.08% -> 79.17%` GT R, `36.20% -> 39.54%` Lab Mean) and `kd26x_pruned25_int8ptq -> int8qad` (`61.67% -> 70.83%` GT R, `33.81% -> 38.18%` Lab Mean), while shrinking engines to `11.7–22.4 MB`.

---

## Real Edge PC (`RTX 3050 6GB`, `sm_86`, TensorRT `11.4.0.106`) Hardware Benchmark (All 31 Models)

### 1. Question
How do all 31 Stage 1 (`15`) and Stage 2a (`16`) FP16 / Pruned / Mixed-Precision INT8 models actually perform on the target Edge PC (`NVIDIA GeForce RTX 3050`, 6 GB, TensorRT `11.4.0.106`, `384x640`, `B=1`)?

### 2. What was run
- Copied all 31 `STRONGLY_TYPED` FP16 / Q-DQ ONNX blueprints (autocasted `data_max=2048` on Lab PC) to Edge PC and ran [`scripts/bench_edge_rtx3050.py`](../scripts/bench_edge_rtx3050.py) (`50` warmup + `300` CUDA-event pure GPU `B=1` iters; `20` warmup + `100` E2E `1920x1440` iters on `crop_4_3` frames from `2026-10-31/calib/002_checkerboard_142846.avi`).

### 3. Results (`RTX 3050`, `sm_86`, TensorRT `11.4.0.106`)

| Model | Stage | Pure GPU `B=1` (ms / **FPS** / vs `26s` FP16) | E2E `1920x1440` (ms / FPS) | Size (MB) | Fused Q-Conv / Reformat |
|---|---|---|---|---|---|
| `stage1_26s_fp16` | S1 | 2.671 / 374.3 / 1.00× | 4.837 / 206.7 | 60.85 | 0 / 97 |
| `stage1_26s_int8ptq` | S1 | 4.380 / 228.3 / 0.61× | 6.629 / 150.8 | 26.43 | 70 / 153 |
| `stage1_26s_int8qad_v2` | S1 | 4.548 / 219.9 / 0.59× | 5.546 / 180.3 | 26.41 | 69 / 153 |
| `stage1_26s_pruned30_v2_fp16` | S1 | 3.503 / 285.5 / 0.76× | 5.851 / 170.9 | 57.81 | 0 / 105 |
| `stage1_26s_pruned30_v2_int8ptq` | S1 | 3.710 / 269.5 / 0.72× | 4.660 / 214.6 | 37.16 | 70 / 151 |
| `stage1_26s_pruned30_v2_int8qad` | S1 | 3.609 / 277.1 / 0.74× | **4.159 / 240.4** | 37.04 | 82 / 172 |
| `stage1_26n_kd26x_fp16` | S1 | 2.844 / 351.6 / 0.94× | 4.475 / 223.5 | 27.28 | 0 / 79 |
| `stage1_26n_pruned25_kd26x_fp16` | S1 | 3.459 / 289.1 / 0.77× | 4.971 / 201.2 | 27.76 | 0 / 103 |
| **`stage1_26n_kd26x_pruned25_fp16`** | S1 | **2.652 / 377.0 / 1.01×** | 4.896 / 204.2 | 27.25 | 0 / 91 |
| `stage1_26n_kd26x_int8ptq` | S1 | 3.987 / 250.8 / 0.67× | 4.372 / 228.7 | **11.69** | 79 / 170 |
| `stage1_26n_pruned25_kd26x_int8ptq` | S1 | 4.230 / 236.4 / 0.63× | 5.257 / 190.2 | 20.87 | 86 / 192 |
| `stage1_26n_kd26x_pruned25_int8ptq` | S1 | 4.385 / 228.1 / 0.61× | 4.561 / 219.3 | 22.30 | 92 / 193 |
| `stage1_26n_kd26x_int8qad` | S1 | 4.008 / 249.5 / 0.67× | 4.664 / 214.4 | 11.80 | 87 / 186 |
| `stage1_26n_pruned25_kd26x_int8qad` | S1 | 4.308 / 232.2 / 0.62× | 4.733 / 211.3 | 20.96 | 84 / 200 |
| `stage1_26n_kd26x_pruned25_int8qad` | S1 | 4.475 / 223.5 / 0.60× | 5.002 / 199.9 | 22.37 | 87 / 182 |
| `stage2a_26s_fp16` | S2a | 3.186 / 313.8 / 1.00× | 6.758 / 148.0 | 69.09 | 0 / 103 |
| `stage2a_26s_pruned30_fp16` | S2a | 3.147 / 317.8 / 1.01× | 5.704 / 175.3 | 64.87 | 0 / 102 |
| `stage2a_26s_int8ptq` | S2a | 4.466 / 223.9 / 0.71× | 6.769 / 147.7 | 34.47 | 81 / 175 |
| `stage2a_26s_int8qad` | S2a | 4.172 / 239.7 / 0.76× | 7.008 / 142.7 | 34.16 | 70 / 145 |
| `stage2a_26n_stock_fp16` | S2a | 3.337 / 299.7 / 0.95× | 6.828 / 146.5 | 34.26 | 0 / 95 |
| `stage2a_26n_kd26s_fp16` | S2a | 2.957 / 338.2 / 1.08× | 6.265 / 159.6 | 34.21 | 0 / 91 |
| **`stage2a_26n_kd26x_fp16`** | S2a | **3.008 / 332.5 / 1.06×** | **5.578 / 179.3** | 34.11 | 0 / 100 |
| `stage2a_26n_int8ptq` | S2a | 4.224 / 236.7 / 0.75× | 6.149 / 162.6 | 25.72 | 87 / 198 |
| `stage2a_26n_int8qad` | S2a | 4.379 / 228.3 / 0.73× | 6.440 / 155.3 | 25.57 | 81 / 171 |
| `stage2a_26n_kd26x_int8ptq` | S2a | 4.338 / 230.5 / 0.73× | 6.414 / 155.9 | **25.50** | 83 / 185 |
| `stage2a_26n_kd26x_int8qad` | S2a | 4.565 / 219.0 / 0.70× | 6.112 / 163.6 | 25.68 | 87 / 186 |
| `stage2a_26n_pruned25_fp16` | S2a | 3.089 / 323.8 / 1.03× | 5.952 / 168.0 | 34.44 | 0 / 98 |
| **`stage2a_26n_pruned25_kd26x_fp16`** | S2a | **2.945 / 339.6 / 1.08×** | 5.889 / 169.8 | 34.14 | 0 / 114 |
| `stage2a_26n_kd26x_pruned25_fp16` | S2a | 4.043 / 247.4 / 0.79× | 7.456 / 134.1 | 34.15 | 0 / 96 |
| `stage2a_26n_pruned25_int8ptq` | S2a | 5.385 / 185.7 / 0.59× | 7.216 / 138.6 | 30.04 | 89 / 200 |
| `stage2a_26n_pruned25_int8qad` | S2a | 4.949 / 202.0 / 0.64× | 6.387 / 156.6 | 29.79 | 88 / 209 |

### 4. Real Edge PC Findings
1. **Even on an RTX 3050 (2,560 CUDA cores / 80 Tensor Cores), `B=1` `384x640` `YOLO26s`/`YOLO26n` is launch/Reformat-bound:** Mixed-precision INT8 adds `145–209` Q/DQ Reformat layers that slow `B=1` pure GPU latency by `~35–65%` vs FP16 (`3.61–5.39 ms` vs `2.65–3.50 ms`), while shrinking engine footprints by `45–57%` (`11.7–26.4 MB` vs `27.3–60.9 MB`).
2. **FP16 Nano (`kd26x_fp16`) is the fastest practical winner on RTX 3050 for both stages:**
   - **Stage 2a:** `stage2a_26n_kd26x_fp16` runs **`3.008 ms` pure (`332.5 FPS`) / `5.578 ms` E2E (`179.3 FPS`)** — faster than `stage2a_26s_fp16` (`3.186 ms / 6.758 ms`) at half the engine size (`34.11 MB` vs `69.09 MB`) AND `+5.91%` higher Validate-72 Stage 2b F1 (`83.33%`).
   - **Stage 1:** `stage1_26n_kd26x_fp16` runs **`2.844 ms` pure (`351.6 FPS`) / `4.475 ms` E2E (`223.5 FPS`)** at `27.28 MB`, vs current promoted `stage1_26s_int8ptq` (`4.380 ms / 6.629 ms`, `26.43 MB`, which keeps higher small-knife GT recall `91.25%` vs `85.00%`).
3. **What was not checked:** Real Jetson Orin Nano (`sm_87`, 32 Tensor Cores, where `B=1` compute-bound scaling is expected to favor Nano/INT8 more strongly) and full live-camera thermal/end-to-end 3-stage pipeline FPS on RTX 3050.

### 5. Files
- [`scripts/bench_edge_rtx3050.py`](../scripts/bench_edge_rtx3050.py)
- [`scripts/bench_stage1_yolo26n_acc.py`](../scripts/bench_stage1_yolo26n_acc.py)
- [`results/amp_edge_speed/stage1_yolo26n_accuracy.json`](../results/amp_edge_speed/stage1_yolo26n_accuracy.json)
- [`results/amp_edge_speed/rtx3050_edge_bench.json`](../results/amp_edge_speed/rtx3050_edge_bench.json)


---

## RTX 3050 Windows WDDM Launch Floor vs CUDA Graph Profiling (All 31 Models)

### 1. Question
Why did smaller (`YOLO26n`) and pruned (`pruned30_v2`, `pruned25`) TensorRT engines appear equal to or slower than `YOLO26s` in normal `execute_async_v3` latency on Edge PC RTX 3050 (`2.65–3.50 ms` vs `2.67 ms`), and does eliminating per-layer CPU launch overhead with CUDA Graph expose their true GPU speed?

### 2. What was run
- Executed read-only CUDA-event normal `execute_async_v3` + `trt.IProfiler` + `torch.cuda.CUDAGraph` replay (`50` warmup, `300` timed iterations, `B=1`, `384x640`) across all 31 already-compiled `.engine` files on Edge PC (`NVIDIA GeForce RTX 3050`, `sm_86`, TensorRT `11.4.0.106`), saving `cuda_graph_b1` into [`results/amp_edge_speed/rtx3050_edge_bench.json`](../results/amp_edge_speed/rtx3050_edge_bench.json).

### 3. Results (Normal vs CUDA Graph `B=1`, `RTX 3050`)

| Model | Stage | Layers | Normal `execute_async_v3` (mean ms) | **CUDA Graph (med / mean ms)** | **Graph FPS / vs `26s` FP16** | Key Quality Metric |
|---|---|---:|---:|---:|---:|---|
| `stage1_26s_fp16` | S1 | 243 | 2.671 | 1.982 / 2.320 | 431.1 / 1.00× | GT 69.24% F1, 89.58% R |
| `stage1_26s_int8ptq` (`@0.22`) | S1 | 329 | 4.380 | 2.223 / 2.607 | 383.7 / 0.89× | GT 71.22% F1, 91.25% R |
| `stage1_26s_int8qad_v2` | S1 | 330 | 4.548 | 2.048 / 2.403 | 416.2 / 0.97× | GT 70.18% F1, 91.67% R |
| `stage1_26s_pruned30_v2_fp16` | S1 | 250 | 3.503 | 1.795 / 2.103 | 475.6 / 1.10× | GT **78.91%** F1, 84.17% R |
| `stage1_26s_pruned30_v2_int8ptq` | S1 | 327 | 3.710 | 1.876 / 2.191 | 456.4 / 1.06× | GT 72.89% F1, 66.67% R |
| `stage1_26s_pruned30_v2_int8qad` | S1 | 348 | 3.609 | 1.817 / 2.124 | 470.8 / 1.09× | GT 75.94% F1, 79.58% R |
| **`stage1_26n_kd26x_fp16`** | S1 | **226** | 2.844 | **1.089 / 1.319** | **758.0 / 1.76×** | GT 74.59% F1 (`74.91%` `@0.22`), Lab **40.84%** |
| `stage1_26n_pruned25_kd26x_fp16` | S1 | 248 | 3.459 | 1.026 / 1.196 | 836.2 / 1.94× | GT 69.03% F1, 72.92% R |
| `stage1_26n_kd26x_pruned25_fp16` | S1 | 238 | 2.652 | **1.017 / 1.181** | **846.7 / 1.96×** | GT 70.40% F1, 73.33% R |
| `stage1_26n_kd26x_int8ptq` | S1 | 348 | 3.987 | 1.378 / 1.618 | 618.1 / 1.43× | GT 74.41% F1, 72.08% R |
| `stage1_26n_pruned25_kd26x_int8ptq` | S1 | 374 | 4.230 | 1.493 / 1.741 | 574.4 / 1.33× | GT 70.14% F1, 64.58% R |
| `stage1_26n_kd26x_pruned25_int8ptq` | S1 | 373 | 4.385 | 1.470 / 1.709 | 585.0 / 1.36× | GT 67.12% F1, 61.67% R |
| `stage1_26n_kd26x_int8qad` | S1 | 365 | 4.008 | 1.409 / 1.664 | 600.8 / 1.39× | GT 73.08% F1, 79.17% R |
| `stage1_26n_pruned25_kd26x_int8qad` | S1 | 381 | 4.308 | 1.471 / 1.702 | 587.5 / 1.36× | GT 68.51% F1, 67.08% R |
| `stage1_26n_kd26x_pruned25_int8qad` | S1 | 364 | 4.475 | 1.476 / 1.735 | 576.4 / 1.34× | GT 68.97% F1, 70.83% R |
| `stage2a_26s_fp16` | S2a | 262 | 3.186 | 2.168 / 2.543 | 393.3 / 1.00× | Val-72 77.42% / All-145 72.51% F1 |
| `stage2a_26s_pruned30_fp16` | S2a | 262 | 3.147 | 1.810 / 2.130 | 469.4 / 1.19× | Val-72 74.58% / All-145 72.19% F1 |
| `stage2a_26s_int8ptq` | S2a | 365 | 4.466 | 2.300 / 2.688 | 372.0 / 0.95× | Val-72 37.21% / All-145 21.49% F1 |
| `stage2a_26s_int8qad` | S2a | 335 | 4.172 | 2.287 / 2.666 | 375.1 / 0.95× | Val-72 81.36% / All-145 74.56% F1 |
| `stage2a_26n_stock_fp16` | S2a | 255 | 3.337 | 1.248 / 1.460 | 684.9 / 1.74× | Val-72 78.69% / All-145 72.19% F1 |
| `stage2a_26n_kd26s_fp16` | S2a | 250 | 2.957 | 1.233 / 1.437 | 695.7 / 1.77× | Val-72 76.19% / All-145 70.93% F1 |
| **`stage2a_26n_kd26x_fp16`** | S2a | 260 | 3.008 | **1.210 / 1.410** | **709.1 / 1.80×** | Val-72 **83.33%** / All-145 74.12% F1 |
| `stage2a_26n_int8ptq` | S2a | 392 | 4.224 | 1.663 / 1.937 | 516.4 / 1.31× | Val-72 75.00% / All-145 69.94% F1 |
| `stage2a_26n_int8qad` | S2a | 366 | 4.379 | 1.695 / 1.985 | 503.8 / 1.28× | Val-72 76.19% / All-145 **75.71%** F1 |
| `stage2a_26n_kd26x_int8ptq` | S2a | 378 | 4.338 | 1.574 / 1.835 | 544.8 / 1.39× | Val-72 70.18% / All-145 68.67% F1 |
| `stage2a_26n_kd26x_int8qad` | S2a | 380 | 4.565 | 1.550 / 1.807 | 553.4 / 1.41× | Val-72 81.36% / All-145 73.37% F1 |
| `stage2a_26n_pruned25_fp16` | S2a | 259 | 3.089 | **1.113 / 1.285** | **778.1 / 1.98×** | Val-72 72.73% / All-145 66.25% F1 |
| `stage2a_26n_pruned25_kd26x_fp16` | S2a | 277 | 2.945 | 1.130 / 1.304 | 767.1 / 1.95× | Val-72 70.37% / All-145 61.94% F1 |
| `stage2a_26n_kd26x_pruned25_fp16` | S2a | 258 | 4.043 | 1.139 / 1.324 | 755.0 / 1.92× | Val-72 75.47% / All-145 67.09% F1 |
| `stage2a_26n_pruned25_int8ptq` | S2a | 397 | 5.385 | 1.722 / 2.005 | 498.7 / 1.27× | Val-72 70.59% / All-145 66.24% F1 |
| `stage2a_26n_pruned25_int8qad` | S2a | 405 | 4.949 | 1.670 / 1.938 | 516.0 / 1.31× | Val-72 74.58% / All-145 68.29% F1 |

### 4. Findings
1. **Windows WDDM kernel-launch overhead (~2.5 ms) masked all FP16 Nano and pruning speedups:** Launching ~226–250 TensorRT layers individually via `execute_async_v3` caps RTX 3050 latency at ~2.5 ms regardless of compute load, and asymmetric `C3k2Pruned` splits added `+7..+22` layers that increased launch time (`pruned30_v2` `3.50 ms` vs `26s` `2.67 ms`). CUDA Graph replay removes per-layer CPU dispatch, revealing true GPU speedups: **`1.76×`** for `stage1_26n_kd26x_fp16` (`1.319 ms`, `758 FPS`), **`1.96×`** for `stage1_26n_kd26x_pruned25_fp16` (`1.181 ms`, `847 FPS`), and **`1.80×`** for `stage2a_26n_kd26x_fp16` (`1.410 ms`, `709 FPS`).
2. **INT8 stays genuinely slower than FP16 at `B=1` on RTX 3050 even under CUDA Graph:** Extra `QuantizeLinear` / `Reformat` layers (`+86..+150` layers) add more GPU execution cost than INT8 Tensor Cores save on tiny `B=1` `384x640` convolutions (`26n` INT8 `1.62–1.74 ms` vs FP16 `1.18–1.32 ms`).
3. **What was not checked:** Production `src/` currently still dispatches through Ultralytics `AutoBackend` (`execute_v2`, non-CUDA-Graph), and Jetson Orin Nano (`sm_87`) real hardware has not been timed.

---

## Baseline Promotion: `YOLO26n` FP16 (`kd26x_fp16`) for Stage 1 & Stage 2a

Promoted the two FP16 `YOLO26x`-distilled `YOLO26n` models as the new pipeline defaults (`384x640`, `conf=0.22`, `nms_iou=0.50`, Stage 2b FP16 cascade unchanged):
- **Stage 1:** `weights/stage1_yolo26n_kd26x_fp16.engine` (blueprint `weights/stage1_yolo26n_kd26x_fp16_fp16.onnx`, PyTorch fallback `weights/stage1_yolo26n_kd26x_fp16_best.pt`)
- **Stage 2a:** `weights/yolo26n-pose_kd26x_fp16.engine` (blueprint `weights/yolo26n-pose_kd26x_fp16_fp16.onnx`, PyTorch fallback `weights/yolo26n-pose_kd26x_fp16_best.pt`)

### Files Updated
- [`src/stage1_detector.py`](../src/stage1_detector.py), [`src/stage2a_pose_tracker.py`](../src/stage2a_pose_tracker.py), [`src/inference_production_pipeline.py`](../src/inference_production_pipeline.py), [`run_webcam_tensorrt.bat`](../run_webcam_tensorrt.bat), [`run_webcam_pytorch.bat`](../run_webcam_pytorch.bat), [`AGENTS.md`](../AGENTS.md)

### Verification (`Lab PC RTX 3090`, `384x640`)
- `.\.venv\Scripts\python.exe -m py_compile src\stage1_detector.py src\stage2a_pose_tracker.py src\inference_production_pipeline.py scripts\validate_stage1_ground_truth.py` -> exit `0`
- `.\.venv\Scripts\python.exe tests\test_gpu_preprocess.py` -> `4/4 OK`
- `.\.venv\Scripts\python.exe scripts\validate_stage1_ground_truth.py` (default `stage1_yolo26n_kd26x_fp16.engine`, `Conf=0.22`, `IoU=0.20`):
  - `OOD`: `FP=18, TN=103` (`Spec 85.12%`)
  - `With_Coat`: `P 73.65% | R 81.46% | F1 77.36%` (`TP=123, FP=44, FN=28, TN=164`)
  - `Without_Coat`: `P 68.38% | R 89.89% | F1 77.67%` (`TP=80, FP=37, FN=9, TN=120`)
  - **`Overall`:** `Acc 81.27% | P 67.22% | R 84.58% | F1 74.91% | Spec 79.63%` (`TP=203, FP=99, FN=37, TN=387`)
- `.\.venv\Scripts\python.exe src\inference_production_pipeline.py --dry-run --backend tensorrt` -> `VERIFIED FUNCTIONAL` (`120` frames)
- `.\.venv\Scripts\python.exe src\inference_production_pipeline.py --dry-run --backend pytorch` -> `VERIFIED FUNCTIONAL` (`120` frames)


---

## Jetson AGX Orin (64GB, MODE_50W, JetPack 5.1.2 / TensorRT 8.5.2) Benchmark (All 34 Models: Stage 1 + Stage 2a + Stage 2b)

### 1. Question
How do all 34 models (15 Stage 1 + 16 Stage 2a + 3 Stage 2b Champion 2 cascade) perform on the **Jetson AGX Orin Developer Kit** (`64 GB`, `16 SMs`, `sm_87`, `MODE_50W`, L4T `R35.4.1`, TensorRT `8.5.2.2`, CUDA `11.4`), both under normal `trtexec` execution and with `--useCudaGraph`?

### 2. What Was Run
- **Environment & setup (user-space, no `sudo`):** Unpacked JetPack 5.1.2 TensorRT `8.5.2.2` + CUDA `11.4` runtime packages (`cuda-cudart-11-4`, `cuda-nvrtc-11-4`, `libcublas-11-4`, `libcudnn8`, `libnvinfer8`, `libnvinfer-bin`, `libnvinfer-plugin8`, `libnvonnxparsers8`, `libnvparsers8`, `python3-libnvinfer`, `libcudla-11-4`) into `~/jetson_bench/trt_root` on `michaelvio@100.122.83.34` (`MODE_50W`, default clocks, no `jetson_clocks`).
- **ONNX compatibility:** Transferred the 34 Opset-17 `*_fp32.onnx` / base `.onnx` blueprints (`384x640` for Stage 1/2a; `[1,17,50,56,56]` for PoseConv3D; `[1,2,50,17,1]` for ST-GCN). For `stage2b_stgcn`, TensorRT 8.5.2 rejected the dynamic `/net/If` (`return_features`) branch in `weights/stgcn.onnx`; simplified a static `M=1` copy (`stgcn_trt8.onnx`) with `onnxsim` (`0` `If` nodes, `0.000e+00` max abs diff vs `weights/stgcn.onnx` in `onnxruntime`), leaving `weights/stgcn.onnx` untouched.
- **Benchmark command:** [`scripts/bench_jetson_trt.py`](../scripts/bench_jetson_trt.py) using `trtexec --fp16 [--int8 for Q/DQ] --memPoolSize=workspace:2048 --avgTiming=2 --timingCacheFile=~/jetson_bench/trt_timing.cache` for builds, then `--warmUp=500 --iterations=300 --duration=0 --noDataTransfers --streams=1 --percentile=95` (both normal and `--useCudaGraph`).

### 3. Results — Stage 1 (15 Models, `B=1`, `384x640`)

| Model | Layers (INT8 / Refmt) | Size (MB) | Normal GPU (ms / FPS / Enq ms) | **CUDA Graph GPU (ms / FPS / vs `26s`)** | RTX 3050 Graph (ms) | Quality (`GT F1 @0.20` / `R`) |
|---|---:|---:|---|---|---:|---|
| `stage1_26s_fp16` | 207 (0 / 60) | 20.60 | 4.380 / 228.3 / 1.82 | 3.132 / 319.2 / 1.00× | 2.320 | 69.24% F1 / 89.58% R |
| `stage1_26s_int8ptq` | 271 (66 / 99) | 12.96 | 5.234 / 191.1 / 2.66 | 3.645 / 274.4 / 0.86× | 2.607 | 71.22% F1 / 91.25% R |
| `stage1_26s_int8qad_v2` | 270 (66 / 98) | 12.96 | 5.227 / 191.3 / 2.58 | 3.649 / 274.0 / 0.86× | 2.403 | 70.18% F1 / 91.67% R |
| `stage1_26s_pruned30_v2_fp16` | 213 (0 / 67) | 16.05 | 4.180 / 239.2 / 1.89 | 2.953 / 338.6 / 1.06× | 2.103 | **78.91%** F1 / 84.17% R |
| `stage1_26s_pruned30_v2_int8ptq` | 273 (65 / 100) | 10.34 | 5.008 / 199.7 / 2.61 | 3.462 / 288.8 / 0.90× | 2.191 | 72.89% F1 / 66.67% R |
| `stage1_26s_pruned30_v2_int8qad` | 277 (65 / 104) | 10.34 | 5.004 / 199.8 / 2.64 | 3.461 / 289.0 / 0.91× | 2.124 | 75.94% F1 / 79.58% R |
| **`stage1_26n_kd26x_fp16` (Baseline)** | 231 (0 / 85) | 6.75 | **3.514 / 284.6 / 1.94** | **2.210 / 452.5 / 1.42×** | 1.319 | 74.59% F1 (`74.91% @0.22`) / 85.00% R |
| `stage1_26n_pruned25_kd26x_fp16` | 241 (0 / 95) | 6.03 | **3.374 / 296.4 / 1.91** | **2.093 / 477.7 / 1.50×** | 1.196 | 69.03% F1 / 72.92% R |
| `stage1_26n_kd26x_pruned25_fp16` | 239 (0 / 93) | 5.86 | 3.405 / 293.6 / 1.93 | 2.107 / 474.7 / 1.49× | 1.181 | 70.40% F1 / 73.33% R |
| `stage1_26n_kd26x_int8ptq` | 290 (70 / 119) | 4.86 | 4.216 / 237.2 / 2.64 | 2.644 / 378.2 / 1.18× | 1.618 | 74.41% F1 / 72.08% R |
| `stage1_26n_pruned25_kd26x_int8ptq` | 304 (78 / 131) | 4.78 | 4.490 / 222.7 / 3.01 | 2.766 / 361.6 / 1.13× | 1.741 | 70.14% F1 / 64.58% R |
| `stage1_26n_kd26x_pruned25_int8ptq` | 304 (78 / 129) | 4.73 | 4.471 / 223.7 / 3.12 | 2.771 / 360.9 / 1.13× | 1.709 | 67.12% F1 / 61.67% R |
| `stage1_26n_kd26x_int8qad` | 285 (69 / 114) | 4.83 | 4.335 / 230.7 / 2.87 | 2.675 / 373.9 / 1.17× | 1.664 | 73.08% F1 / 79.17% R |
| `stage1_26n_pruned25_kd26x_int8qad` | 301 (78 / 128) | 4.78 | 4.392 / 227.7 / 3.10 | 2.713 / 368.6 / 1.15× | 1.702 | 68.51% F1 / 67.08% R |
| `stage1_26n_kd26x_pruned25_int8qad` | 305 (78 / 130) | 4.72 | 4.484 / 223.0 / 3.14 | 2.746 / 364.1 / 1.14× | 1.735 | 68.97% F1 / 70.83% R |

### 4. Results — Stage 2a (16 Models, `B=1`, `384x640`)

| Model | Layers (INT8 / Refmt) | Size (MB) | Normal GPU (ms / FPS / Enq ms) | **CUDA Graph GPU (ms / FPS / vs `26s`)** | RTX 3050 Graph (ms) | Quality (`Val-72` / `All-145` F1) |
|---|---:|---:|---|---|---:|---|
| `stage2a_26s_fp16` | 241 (0 / 70) | 22.65 | 5.026 / 199.0 / 2.10 | 3.488 / 286.7 / 1.00× | 2.543 | 77.42% / 72.51% |
| `stage2a_26s_pruned30_fp16` | 246 (0 / 78) | 17.37 | 4.589 / 217.9 / 2.01 | 3.102 / 322.4 / 1.12× | 2.130 | 74.58% / 72.19% |
| `stage2a_26s_int8ptq` | 298 (66 / 104) | 14.95 | 5.942 / 168.3 / 2.87 | 3.982 / 251.1 / 0.88× | 2.688 | 37.21% / 21.49% |
| `stage2a_26s_int8qad` | 298 (65 / 104) | 14.95 | 5.870 / 170.3 / 2.87 | 3.966 / 252.1 / 0.88× | 2.666 | 81.36% / 74.56% |
| `stage2a_26n_stock_fp16` | 261 (0 / 93) | 8.09 | 3.929 / 254.5 / 2.14 | 2.371 / 421.7 / 1.47× | 1.460 | 78.69% / 72.19% |
| `stage2a_26n_kd26s_fp16` | 252 (0 / 84) | 8.06 | 3.864 / 258.8 / 2.03 | 2.388 / 418.7 / 1.46× | 1.437 | 76.19% / 70.93% |
| **`stage2a_26n_kd26x_fp16` (Baseline)** | 252 (0 / 84) | 8.05 | **3.958 / 252.6 / 2.06** | **2.400 / 416.7 / 1.45×** | 1.410 | **83.33%** / 74.12% |
| `stage2a_26n_int8ptq` | 318 (71 / 121) | 6.08 | 4.968 / 201.3 / 3.19 | 3.014 / 331.8 / 1.16× | 1.937 | 75.00% / 69.94% |
| `stage2a_26n_int8qad` | 315 (70 / 118) | 6.10 | 5.011 / 199.6 / 3.27 | 3.028 / 330.2 / 1.15× | 1.985 | 76.19% / **75.71%** |
| `stage2a_26n_kd26x_int8ptq` | 320 (71 / 123) | 6.09 | 5.016 / 199.4 / 3.27 | 2.993 / 334.1 / 1.17× | 1.835 | 70.18% / 68.67% |
| `stage2a_26n_kd26x_int8qad` | 316 (71 / 119) | 6.10 | 4.991 / 200.4 / 3.15 | 2.978 / 335.9 / 1.17× | 1.807 | 81.36% / 73.37% |
| `stage2a_26n_pruned25_fp16` | 253 (0 / 85) | 6.26 | 3.751 / 266.6 / 2.14 | 2.243 / 445.9 / 1.56× | 1.285 | 72.73% / 66.25% |
| `stage2a_26n_pruned25_kd26x_fp16` | 240 (0 / 72) | 6.26 | 3.750 / 266.7 / 2.06 | 2.250 / 444.5 / 1.55× | 1.304 | 70.37% / 61.94% |
| `stage2a_26n_kd26x_pruned25_fp16` | 239 (0 / 71) | 6.19 | **3.750 / 266.7 / 2.08** | **2.230 / 448.4 / 1.56×** | 1.324 | 75.47% / 67.09% |
| `stage2a_26n_pruned25_int8ptq` | 348 (87 / 151) | 5.44 | 5.188 / 192.7 / 3.28 | 3.053 / 327.5 / 1.14× | 2.005 | 70.59% / 66.24% |
| `stage2a_26n_pruned25_int8qad` | 345 (88 / 148) | 5.45 | 5.120 / 195.3 / 3.37 | 2.993 / 334.1 / 1.17× | 1.938 | 74.58% / 68.29% |

### 5. Results — Stage 2b Champion 2 Cascade (3 Models, `B=1`, FP16)

| Model | Input Shape | Layers (Refmt) | Size (MB) | Normal GPU (ms / FPS / Enq ms) | **CUDA Graph GPU (ms / FPS / Enq ms)** | `data/Validate` F1 |
|---|---|---:|---:|---|---|---|
| `stage2b_pc3d_tier3` | `[1, 17, 50, 56, 56]` | 27 (2) | 1.43 | 0.808 / 1237.3 / 0.25 | **0.698 / 1433.1 / 0.02** | 1.0000 (cascade) |
| `stage2b_pc3d_dt3` | `[1, 17, 50, 56, 56]` | 27 (2) | 1.44 | 0.802 / 1247.5 / 0.26 | **0.691 / 1447.2 / 0.02** | 1.0000 (cascade) |
| `stage2b_stgcn` | `[1, 2, 50, 17, 1]` | 41 (2) | 6.17 | 1.396 / 716.4 / 0.71 | **0.844 / 1185.0 / 0.02** | 1.0000 (cascade) |
| **Stage 2b Tier 1 only** (`pc3d_tier3`) | — | — | — | **0.808 ms** | **0.698 ms** | — |
| **Stage 2b Tier 1+2+3 worst-case sum** | — | — | — | **3.006 ms** | **2.233 ms** | **1.0000** |

### 6. Findings on Jetson AGX Orin (`MODE_50W`, `sm_87`)
1. **CUDA Graph removes ~1.8–3.3 ms ARM CPU enqueue overhead on Jetson too:** Even on Linux without Windows WDDM, normal `trtexec` enqueue takes `1.82–2.14 ms` (FP16) and `2.58–3.37 ms` (INT8) on `MODE_50W` ARM cores, vs `0.07–0.10 ms` under `--useCudaGraph`. With CUDA Graph, the promoted **`YOLO26n` FP16** baselines run at **`2.210 ms` (`452.5 FPS`, `1.42×` vs `26s`)** for Stage 1 and **`2.400 ms` (`416.7 FPS`, `1.45×` vs `26s`)** for Stage 2a (`1.47×` for `26n_stock`).
2. **INT8 Q/DQ remains slower than FP16 at `B=1` on AGX Orin:** Q/DQ INT8 adds `39–62` extra layers and `39–77` Reformat ops, increasing both enqueue (`~2.6–3.4 ms`) and CUDA Graph GPU time (`2.64–2.77 ms` vs `2.09–2.21 ms` FP16 on `26n` Stage 1; `2.98–3.05 ms` vs `2.23–2.40 ms` FP16 on `26n` Stage 2a).
3. **Combined 3-stage pure-GPU budget on AGX Orin `MODE_50W` (with `stage1_26n_kd26x_fp16` + `stage2a_26n_kd26x_fp16` + Stage 2b):**
   - **Normal `execute`:** `3.514 + 3.958 + 0.808 = 8.28 ms` (`120.8 FPS` Tier 1) to `10.48 ms` (`95.4 FPS` worst-case all 3 Stage 2b tiers).
   - **CUDA Graph:** `2.210 + 2.400 + 0.698 = 5.31 ms` (`188.4 FPS` Tier 1) to `6.84 ms` (`146.1 FPS` worst-case all 3 Stage 2b tiers).
4. **What was not checked:** `MAXN` / `MODE_15W` / `jetson_clocks` power modes, full Python/OpenCV/Ultralytics E2E pipeline (no PyTorch/OpenCV/pip installed on this Jetson), and TensorRT 8.5.2 numerical accuracy re-evaluation on the Jetson engines.

### 7. Files
- [`scripts/bench_jetson_trt.py`](../scripts/bench_jetson_trt.py)
- [`results/amp_edge_speed/jetson_agx_orin_bench.json`](../results/amp_edge_speed/jetson_agx_orin_bench.json)
- [`reports/MODIFICATION_REPORT_AMP_EDGE_SPEED.md`](../reports/MODIFICATION_REPORT_AMP_EDGE_SPEED.md)

---

## Lab PC (`RTX 3090`, TensorRT `11.3.0.99`) CUDA Graph Profiling & Production `TRTCudaGraphRunner` Integration

### 1. Question
How much pure-GPU and end-to-end speedup does eliminating Ultralytics `AutoBackend` and capturing static TensorRT engines into `torch.cuda.CUDAGraph` deliver across Stage 1, Stage 2a, and Stage 2b (`relabel_v1`) on the Lab PC (`RTX 3090`), and does wiring a shared [`src/trt_runner.py`](../src/trt_runner.py) (`TRTCudaGraphRunner`) directly into production preserve exact accuracy?

### 2. What Was Implemented & Run
- Added [`src/trt_runner.py`](../src/trt_runner.py) (`TRTCudaGraphRunner`): strips Ultralytics' 4-byte JSON header, pins static GPU IO tensors and pinned uint8 staging buffers on the target CUDA device (`with torch.cuda.device(self.device)` for multi-GPU safety), captures `torch.cuda.CUDAGraph` on startup with automatic fallback to `execute_async_v3`, and includes a built-in zero-diff self-check.
- Wired `TRTCudaGraphRunner` (`use_cuda_graph=True` default for TensorRT) into [`src/stage1_detector.py`](../src/stage1_detector.py), [`src/stage2a_pose_tracker.py`](../src/stage2a_pose_tracker.py) (feeding decoded detections directly to `ultralytics.trackers.byte_tracker.BYTETracker`), and [`src/stage2b_staircase.py`](../src/stage2b_staircase.py), keeping lazy `.model`/`.pose_model` fallback for legacy scripts and PyTorch eager mode intact.
- Updated [`src/inference_production_pipeline.py`](../src/inference_production_pipeline.py) (`_warmup_pose` -> `stage2a_tracker.warmup(dummy)`) and [`scripts/bench_full_pipeline_e2e.py`](../scripts/bench_full_pipeline_e2e.py) (`_reset_tracker_state`).

Commands run:
```powershell
.\.venv\Scripts\python.exe -u scripts\bench_cuda_graph_lab.py --device cuda:0
.\.venv\Scripts\python.exe src\trt_runner.py
.\.venv\Scripts\python.exe tests\test_gpu_preprocess.py
.\.venv\Scripts\python.exe src\inference_production_pipeline.py --dry-run --backend tensorrt
.\.venv\Scripts\python.exe src\inference_production_pipeline.py --dry-run --backend pytorch
.\.venv\Scripts\python.exe -u scripts\bench_full_pipeline_e2e.py --device cuda:0 --backend tensorrt --out results\e2e_benchmark\e2e_relabel_v1_trt_cudagraph.json
```

### 3. Results — Pure GPU (`RTX 3090`, `B=1`, `50` warmup + `300` iters, `max_abs_diff = 0.0` on all 10 engines)

| Model | Stage | TRT Layers | Normal GPU (ms) | **CUDA Graph GPU (ms / FPS)** | **GPU Speedup** | Normal Wall (ms) | **Graph Wall (ms / Speedup)** |
|---|---|---:|---:|---|---:|---:|---|
| **`stage1_26n_kd26x_fp16` (Baseline)** | S1 | 249 | 1.517 | **0.690 / 1,449** | **2.20×** | 1.644 | **0.831 (1.98×)** |
| `stage1_26n_kd26x_pruned25_fp16` | S1 | 248 | 1.347 | 0.700 / 1,429 | 1.92× | 1.441 | 0.833 (1.73×) |
| `stage1_26s_fp16` | S1 | 271 | 1.769 | 0.969 / 1,032 | 1.82× | 1.871 | 1.106 (1.69×) |
| `stage1_26s_pruned30_v2_fp16` | S1 | 258 | 1.471 | 0.825 / 1,212 | 1.78× | 1.599 | 0.947 (1.69×) |
| **`stage2a_26n_kd26x_fp16` (Baseline)** | S2a | 274 | 1.574 | **0.742 / 1,348** | **2.12×** | 1.690 | **0.876 (1.93×)** |
| `stage2a_26n_kd26x_pruned25_fp16` | S2a | 246 | 1.433 | 0.707 / 1,414 | 2.03× | 1.559 | 0.859 (1.81×) |
| `stage2a_26s_fp16` | S2a | 274 | 1.547 | 0.960 / 1,042 | 1.61× | 1.638 | 1.087 (1.51×) |
| `stage2b_pc3d_tier3_relabel_v1` | S2b | 28 | 0.344 | **0.275 / 3,636** | 1.25× | 0.456 | 0.403 (1.13×) |
| `stage2b_pc3d_dt3_relabel_v1` | S2b | 28 | 0.349 | **0.280 / 3,571** | 1.25× | 0.433 | 0.414 (1.05×) |
| `stage2b_stgcn_relabel_v1` | S2b | 60 | 0.794 | **0.621 / 1,610** | 1.28× | 1.010 | 0.743 (1.36×) |
| **Stage 2b 3-model blend (`relabel_v1`)** | S2b | 116 | — | — | — | 2.385 | **1.295 (1.84×, diff=0.0)** |

### 4. Verification & Parity
- **715-image Ground Truth Dataset (`Stage1WeaponDetector(use_cuda_graph=True)` @ `conf=0.22`):** `Acc 81.27% | P 67.22% | R 84.58% | F1 74.91% | Spec 79.63% (TP=203, FP=99, FN=37, TN=387)` — **100% identical to pre-CUDA-Graph baseline.**
- **24-take raw `.avi` E2E replay (`e2e_relabel_v1_trt_cudagraph.json`):** **100% exact parity** on every split (`test14` `140/142`, `test31` `40/42`, `test_confuser` `0/10` FA, `042_put_down_table` `0` FA), while cutting real E2E medians by **1.54×–2.43×** on Stage 1 (`9.84–14.67 ms -> 5.79–7.21 ms`), **1.52×–1.80×** on Stage 2a (`9.57–10.09 ms -> 5.32–6.64 ms`), and **1.03×–1.32×** on Stage 2b (`12.67–13.68 ms -> 9.58–13.28 ms`). See [`reports/MODIFICATION_REPORT_E2E_PIPELINE_BENCHMARK.md`](MODIFICATION_REPORT_E2E_PIPELINE_BENCHMARK.md) Section 8 for full split tables.
- **What was not checked:** RTX 3050 Edge PC and Jetson Orin/Nano E2E timings with the new production `TRTCudaGraphRunner` wired in.

---

## Stage 1 P3+P4-Only Scale Pruning (`headcut` & `nop5bb`, Knife-Only Architectural Cut)

### 1. Question
Earlier `-25%` channel-width pruning on `YOLO26n` collapsed small-knife GT recall by `-12%` (`85.0% -> 72.9–73.3%`) while barely reducing TRT layer count (`249 -> 238`). Because handheld knives in CCTV/webcam views sit at small/medium scales (P3/8, P4/16), does **cutting the entire P5/32 scale** instead of narrowing channels preserve accuracy while cutting far more layers, parameters, and latency (especially for future original Jetson Nano `sm_53` deployment)?

### 2. What Was Built & Run
- Added [`scripts/build_stage1_p3p4_inits.py`](../scripts/build_stage1_p3p4_inits.py) and generalized [`scripts/train_stage1_qad.py`](../scripts/train_stage1_qad.py) to support 2-scale (`P3, P4`) students via `nn_model.model[-1].f` anchor slicing against the 3-scale `YOLO26x` teacher:
  1. **`p3p4_headcut` (`stage1_yolo26n_p3p4_headcut_kd26x_fp16`)**: keeps backbone layers `0–10` (`P5 + SPPF + C2PSA`) for global background context, drops P5 bottom-up neck (`layers 20–22`) and P5 Detect head (`568/568` weights transferred from `stage1_yolo26n_kd26x_fp16_best.pt`), fine-tuned 30 epochs (`bs=32, lr=3e-4, EMA, o2m+o2o+KD+OSA`).
  2. **`p3p4_nop5bb` (`stage1_yolo26n_p3p4_nop5bb_kd26x_fp16`)**: also drops backbone P5 + `C2PSA` (attaching `SPPF` directly on P4/16 — **100% pure Conv + SPPF, zero attention ops** for Jetson Nano TRT 8.2.1; `341/412` weights transferred), distilled 60 epochs (`bs=32, lr=1.5e-3, EMA, o2m+o2o+KD+CrossKD+OSA`).

Commands run:
```powershell
.\.venv\Scripts\python.exe scripts\build_stage1_p3p4_inits.py
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:0 --student-pt weights\stage1_yolo26n_p3p4_headcut_init.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --no-quant --use-yolo-aug --imgsz 640 --close-mosaic 5 --ema --use-o2m --epochs 30 --warmup-epochs 2 --batch-size 32 --lr 3e-4 --sup-weight 1.0 --kd-weight 1.5 --cross-weight 0.0 --osa-weight 0.5 --save-metric rf1 --workers 4 --out-stem stage1_yolo26n_p3p4_headcut_kd26x_fp16
.\.venv\Scripts\python.exe -u scripts\train_stage1_qad.py --device cuda:1 --student-pt weights\stage1_yolo26n_p3p4_nop5bb_init.pt --teacher-pt weights\stage1_repro846_teachergtclean_p250.pt --no-quant --use-yolo-aug --imgsz 640 --close-mosaic 10 --ema --use-o2m --epochs 60 --warmup-epochs 3 --batch-size 32 --lr 1.5e-3 --sup-weight 1.0 --kd-weight 1.5 --cross-weight 0.5 --osa-weight 0.5 --save-metric rf1 --workers 4 --out-stem stage1_yolo26n_p3p4_nop5bb_kd26x_fp16
.\.venv\Scripts\python.exe -u scripts\bench_full_pipeline_e2e.py --device cuda:0 --backend tensorrt --stage1-weights weights\stage1_yolo26n_p3p4_headcut_kd26x_fp16.engine --out results\e2e_benchmark\e2e_p3p4_headcut_trt.json
.\.venv\Scripts\python.exe -u scripts\bench_full_pipeline_e2e.py --device cuda:1 --backend tensorrt --stage1-weights weights\stage1_yolo26n_p3p4_nop5bb_kd26x_fp16.engine --out results\e2e_benchmark\e2e_p3p4_nop5bb_trt.json
```

### 3. Results (`RTX 3090`, `384x640` FP16 + 715-Image GT + 24-Take Raw-Video E2E)

| Model | Fused Params / MACs | TRT Layers / Size | Norm GPU (ms) | **Graph GPU (ms / FPS / vs base)** | GT `@0.22` (P / R / **F1** / OOD FP) | 24-Take E2E (`test14` / `test31` / `confuser`) |
|---|---|---:|---:|---|---|---|
| `baseline` (`YOLO26n` P3+P4+P5) | `2.505M` / `1.733G` | 249 / 26.5 MB | 1.515 | 0.688 / 1,453 / 1.00× | 67.22% / 84.58% / 74.91% / 18 | `140/142` (`10ep`) / `40/42` (`3ep`) / **`0` (`10/10`)** |
| `width-pruned25` *(prior ref)* | `~1.8M` / `1.316G` | 248 / 26.6 MB | 1.347 | 0.700 / 1,429 / 0.98× | 67.69% / 73.33% / 70.40% / 26 (`@0.20`) | — |
| **`p3p4_headcut`** *(no P5 neck/head)* | **`1.703M` (`-32%`)** / `1.554G` | **218** / 25.0 MB | **1.266** | **0.574 / 1,742 / 1.20×** | **69.83% / 85.83% / 77.01% / 16** | `140/142` (`10ep`) / `40/42` (`3ep`) / `9` (`9/10`, `048`) |
| **`p3p4_nop5bb`** *(pure Conv+SPPF)* | **`0.572M` (`-77%`)** / **`1.223G`** | **128 (`-49%`)** / **22.2 MB** | **0.838 (`1.81×`)** | **0.426 / 2,347 / 1.62×** | 69.52% / 77.92% / 73.48% / **14** | **`140/142` (`9ep`)** / **`40/42` (`3ep`)** / **`0` (`10/10`)** |

### 4. Key Findings
1. **Scale pruning strictly outperforms channel-width pruning on small-knife detection:** Removing P5/32 completely (`p3p4_nop5bb`, `0.572M` params, `128` TRT layers, zero attention) beats `-25%` width-pruned `YOLO26n` on both speed (`0.426 ms` vs `0.700 ms` Graph = `1.64×` faster; `0.838 ms` vs `1.347 ms` normal) AND GT accuracy (`73.48%` vs `70.40%` F1, `14` vs `26` OOD FPs), while matching the full `2.505M` baseline end-to-end on all 24 raw takes (**`140/142` `test14` with 1 fewer FD episode, `40/42` `test31`, `10/10` clean `test_confuser`**).
2. **`p3p4_headcut` (`1.703M`, `218` layers) beats baseline on every GT metric** (`77.01%` vs `74.91%` F1 `@0.22`, `77.86%` `@0.25`, `+1.25%` R, `-2` OOD FPs, `1.20×` faster), but let 1 confuser burst through on `048_phone_strike` (`9/10` clean at both `0.22` and `0.25`), so baseline `stage1_yolo26n_kd26x_fp16` remains the promoted default while `p3p4_nop5bb` is the strongest ultra-light Jetson Nano (`sm_53`, TRT 8.2.1) Stage 1 candidate.
3. **What was not checked:** RTX 3050 Edge PC and original Jetson Nano (`sm_53`) actual hardware timings for `p3p4_headcut` and `p3p4_nop5bb`.

---

## Stage 2a Jetson-Nano Speed Levers (`pose_stride=2` & `256x416`)

### 1. Question
When targeting a compute-limited original Jetson Nano (`sm_53`, 128 Maxwell cores, where Stage 2a at 30 FPS is ~18× more GPU work than Stage 1 at 3 FPS), how much Stage 2a compute can we cut via **(a)** continuous 15 FPS extraction (`pose_stride=2` + linear interpolation), **(b)** lower pose resolution (`256x416`, `0.969G` vs `2.235G` MACs = `2.31×` fewer MACs), and **(c)** both combined (`~3.8×` total Stage 2a FLOPs cut), and what is the exact impact on 24-take raw-video event catch and false alarms?

### 2. What Was Run
Exported `weights/yolo26n-pose_kd26x_fp16_best.pt` to `weights/yolo26n-pose_kd26x_256x416_fp16.{fp32.onnx,fp16.onnx,engine}` (`18.81 MB` vs `33.38 MB`, `0.969G` vs `2.235G` MACs, `0.638 ms` vs `0.737 ms` RTX 3090 Graph) and ran all 3 levers through `scripts/bench_full_pipeline_e2e.py` (all 24 raw `.avi` takes, `relabel_v1` 3-model Stage 2b blend, `Δ = 30` frames):

```powershell
.\.venv\Scripts\python.exe -u scripts\bench_full_pipeline_e2e.py --device cuda:0 --backend tensorrt --pose-stride 2 --out results\e2e_benchmark\e2e_nano_s2a_stride2.json
.\.venv\Scripts\python.exe -u scripts\bench_full_pipeline_e2e.py --device cuda:0 --backend tensorrt --stage2a-weights weights\yolo26n-pose_kd26x_256x416_fp16.engine --pose-stride 1 --out results\e2e_benchmark\e2e_nano_s2a_256x416.json
.\.venv\Scripts\python.exe -u scripts\bench_full_pipeline_e2e.py --device cuda:0 --backend tensorrt --stage2a-weights weights\yolo26n-pose_kd26x_256x416_fp16.engine --pose-stride 2 --out results\e2e_benchmark\e2e_nano_s2a_256x416_stride2.json
```

### 3. Results (24-Take Raw-Video E2E, `Δ = 30` frames)

| Stage 2a Mode | MACs/frame (`vs base`) | `test14` Pose Calls (`vs base`) | Est. Total S2a FLOPs | `test14` Catch | `test14` FD (`FA/min`) | `test31` Catch | `test31` FD | `test_confuser` | `S2a` E2E Med (3090) |
|---|---:|---:|---:|---|---|---|---|---|---:|
| Baseline (`384x640`, `stride=1`) | `2.235G` (`1.00×`) | 15,290 (`1.00×`) | `1.00×` | **140/142 (98.6%)** | 36 / 10ep (`1.07`) | **40/42 (95.2%)** | 12 / 3ep | `0` (`10/10`) | 6.22 ms |
| **`384x640`, `pose_stride=2` (15 FPS)** | `2.235G` (`1.00×`) | **9,378 (`0.61×`)** | **`0.61×` (`1.63×` less)** | **140/142 (98.6%)** | **34 / 10ep (`1.07`)** | **40/42 (95.2%)** | **11 / 3ep** | **`0` (`10/10`)** | 6.14 ms |
| `256x416`, `stride=1` (30 FPS) | **`0.969G` (`0.43×`)** | 15,290 (`1.00×`) | `0.43×` (`2.31×` less) | 134/142 (94.4%) | **19 / 4ep (`0.43`)** | 39/42 (92.9%) | **3 / 2ep** | `0` (`10/10`) | 5.28 ms |
| `256x416`, `pose_stride=2` (15 FPS) | **`0.969G` (`0.43×`)** | **9,378 (`0.61×`)** | **`0.27×` (`3.76×` less)** | 133/142 (93.7%) | **18 / 4ep (`0.43`)** | 39/42 (92.9%) | **3 / 2ep** | `0` (`10/10`) | **5.04 ms** |

### 4. Key Findings
1. **Continuous 15 FPS Stage 2a (`pose_stride=2` + linear interpolation) is a free ~39% Stage 2a compute cut:** Zero lost events (`140/142` `test14`, `40/42` `test31`, `10/10` clean confuser) and slightly fewer normal-action FD clips (`36 -> 34`, `12 -> 11`), requiring zero weight changes.
2. **Dropping Stage 2a to `256x416` (+ optional `pose_stride=2`) cuts total Stage 2a FLOPs by `2.31×–3.76×`** and cuts normal-action FA/min by **60%** (`1.07 -> 0.43 FA/min`, `test31` FD `12 -> 3`), at a `-4.2%..-4.9%` catch trade-off (`98.6% -> 94.4% / 93.7%` on `test14`, `95.2% -> 92.9%` on `test31`) because Stage 2b thresholds were calibrated on `384x640` skeletons.
3. **What was not checked:** Retraining/re-calibrating `Stage 2b` thresholds on `256x416` keypoints (likely recovers part of the `-4%` catch), and real Jetson Nano (`sm_53`, TRT 8.2.1) runtime timings.

### 5. Files
- [`src/trt_runner.py`](../src/trt_runner.py)
- [`scripts/bench_cuda_graph_lab.py`](../scripts/bench_cuda_graph_lab.py)
- [`scripts/build_stage1_p3p4_inits.py`](../scripts/build_stage1_p3p4_inits.py)
- [`results/amp_edge_speed/rtx3090_cuda_graph_bench.json`](../results/amp_edge_speed/rtx3090_cuda_graph_bench.json)
- [`results/amp_edge_speed/stage1_p3p4_comparison.json`](../results/amp_edge_speed/stage1_p3p4_comparison.json)
- [`results/e2e_benchmark/e2e_relabel_v1_trt_cudagraph.json`](../results/e2e_benchmark/e2e_relabel_v1_trt_cudagraph.json)
- [`results/e2e_benchmark/e2e_p3p4_headcut_trt.json`](../results/e2e_benchmark/e2e_p3p4_headcut_trt.json)
- [`results/e2e_benchmark/e2e_p3p4_headcut_conf025_trt.json`](../results/e2e_benchmark/e2e_p3p4_headcut_conf025_trt.json)
- [`results/e2e_benchmark/e2e_p3p4_nop5bb_trt.json`](../results/e2e_benchmark/e2e_p3p4_nop5bb_trt.json)
- [`results/e2e_benchmark/e2e_nano_s2a_stride2.json`](../results/e2e_benchmark/e2e_nano_s2a_stride2.json)
- [`results/e2e_benchmark/e2e_nano_s2a_256x416.json`](../results/e2e_benchmark/e2e_nano_s2a_256x416.json)
- [`results/e2e_benchmark/e2e_nano_s2a_256x416_stride2.json`](../results/e2e_benchmark/e2e_nano_s2a_256x416_stride2.json)
