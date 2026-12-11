# Modification Report: Full Raw-Video End-to-End Pipeline Benchmark (`relabel_v1`, TensorRT FP16)

**Status: benchmark complete (`--selftest` + full 24-take raw `.avi` TensorRT FP16 replay). No model weights or production code changed.**

---

## 1. Question & Benchmark Rules

How does the complete production pipeline perform end-to-end from raw video (`1920x1440` / `2560x1440` 4:3-cropped `.avi` @ 30 FPS) to final alarm verdict on all held-out test recordings, using the promoted `relabel_v1` baseline?

**Pipeline under test (all TensorRT FP16 at `384x640`, exact `ProductionHierarchicalPipeline` logic on a deterministic 30 FPS virtual clock):**
1. **Stage 1 (`stage1_yolo26n_kd26x_fp16.engine`)**: 3.0 FPS scan (every 10th frame), `conf=0.22`, `nms_iou=0.50`.
2. **Static / Motion Gate (`WeaponMotionGate`)**: `min_move=0.15`, `static_hits=3`, `max_gap_s=1.5`. `moving` arms/extends (`+3.0 s` active window); `still` / `first` extend only if already active; `static` is discarded.
3. **Stage 2a (`yolo26n-pose_kd26x_fp16.engine` + ByteTrack)**: 50-frame sliding windows (`stride=10`), cold-start strided pose extraction (`missing > 15` -> every 2nd frame + linear interpolation), torso-scale normalization.
4. **Hand Gate (`weapon_in_hand`)**: `max_dist=0.5` torso lengths; drops `far` and `no_person` clips before Stage 2b.
5. **Stage 2b (`relabel_v1` 3-model output blend)**: `poseconv3d_tier3_relabel_v1.engine` + `poseconv3d_dt3_relabel_v1.engine` + `stgcn_relabel_v1.engine`, calibrated at `normal_q99`.

**User-specified evaluation rules:**
- **Gate discards**: count Stage 1 detections discarded before Stage 2a (static/idle gate) and Stage 2a clips discarded before Stage 2b (hand gate).
- **Stage 1 delay tolerance**: temporary Stage 1 misses on a knife are acceptable if a subsequent detection arms/extends Stage 2a in time to cover the violent interval.
- **Event-level catch (`Δ = 30` frames = `1.0 s` primary; sensitivity at `Δ = 15` and `Δ = 0`)**:
  - **Caught In-Series**: `>= 1` final violent clip overlaps `[clear_start, violent_end]`.
  - **Caught Near-Series**: 0 in-series, `>= 1` final violent clip within `±Δ` frames (`w_end >= c0 - Δ and w_start <= c1 + Δ`).
  - **Missed**: 0 final violent clips in or within `±Δ` of the event, attributed to the first blocking stage (`Stage 1` -> `Static Gate` -> `Hand Gate` -> `Stage 2b`).
- **False Detects**: any final violent clip (`>= 1` clip) outside `±Δ` of all violent events on knife-present takes, or **any** final violent clip on `test_confuser` (no knife present, 0 ground-truth knife threats). Consecutive false-detect clips within `30` frames are merged into episodes for FA/min.

---

## 2. What Was Run

```powershell
.venv\Scripts\python.exe scripts/bench_full_pipeline_e2e.py --selftest
.venv\Scripts\python.exe scripts/bench_full_pipeline_e2e.py --device cuda:0 --backend tensorrt --out results/e2e_benchmark/e2e_relabel_v1_trt.json
```

---

## 3. Results

### 3.1 End-to-End Funnel & Gate Discards

| Split | Takes | Frames (min) | S1 Scans | S1 Dets | Discarded Before 2a (`static / first_idle / still_idle`) | S1 Off-Hand / No-Knife FPs Discarded (On-Hand Disc.) | S1 Armed (Blocked) | Clips -> 2a | Discarded Before 2b (`far / no_person`) | Clips -> 2b | Final Violent Clips |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `test14_attacks` | 11 | 17,225 (9.57m) | 1,726 | 712 | **18** (`2 / 15 / 1`) | 0 (18) | 14 (17) | 1,076 | **0** (`0 / 0`) | 1,076 | 502 |
| `test14_normal_mixed` | 1 | 8,704 (4.84m) | 871 | 276 | **27** (`3 / 17 / 7`) | 2 (25) | 7 (24) | 457 | **0** (`0 / 0`) | 457 | 131 |
| `test14` (all) | 12 | 25,929 (14.40m) | 2,597 | 988 | **45** (`5 / 32 / 8`) | 2 (43) | 21 (41) | 1,533 | **0** (`0 / 0`) | 1,533 | 633 |
| `test31` (`002_checkerboard`) | 1 | 6,521 (3.62m) | 653 | 476 | **14** (`12 / 1 / 1`) | 0 (14) | 1 (2) | 648 | **0** (`0 / 0`) | 648 | 199 |
| `test_confuser` (`048`–`057`) | 10 | 12,583 (6.99m) | 1,264 | 22 | **16** (`0 / 16 / 0`) | **16** (0) | 4 (16) | 45 | **0** (`0 / 0`) | 45 | 27 |
| **`stress_put_down_table` (`042`)** *(separate)* | 1 | 3,402 (1.89m) | 341 | 114 | **19** (`6 / 13 / 0`) | 3 (16) | 11 (13) | 244 | **10** (`5 / 5`) | 234 | 0 |

### 3.2 Event-Level Catch, Failure Attribution & Normal-Action False Detects (`Δ = 30` frames / `1.0 s`)

| Split | Total Events (`knife_attack` / `lookalike`) | Caught In-Series | Caught Near-Series | Total Caught (%) | Missed (`S1 / Static / Hand / S2b`) | False-Detect Clips | False-Detect Episodes | Normal min | FA Ep/min |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `test14_attacks` | 132 (`132 / 0`) | 123 | 7 | **130 / 132 (98.5%)** | 2 (`0 / 0 / 0 / 2`) | 8 | 3 | 5.25 | **0.57** |
| `test14_normal_mixed` | 10 (`0 / 10`) | 10 | 0 | **10 / 10 (100.0%)** | 0 (`0 / 0 / 0 / 0`) | 29 | 6 | 4.11 | **1.46** |
| `test14` (all) | 142 (`132 / 10`) | 133 | 7 | **140 / 142 (98.6%)** | 2 (`0 / 0 / 0 / 2`) | 37 | 9 | 9.36 | **0.96** |
| `test31` | 42 (`32 / 10`) | 40 | 0 | **40 / 42 (95.2%)** | 2 (`0 / 0 / 0 / 2`) | 12 | 3 | 1.92 | **1.56** |
| `test_confuser` | 0 (no knife) | — | — | — | — | 27 | 3 | 6.99 | **0.43** *(8/10 takes 0 FA)* |
| `stress_put_down_table` *(separate)* | 0 (normal only) | — | — | — | — | 0 | 0 | 1.89 | **0.00** |

**Tolerance Sensitivity (`test14` / `test31`):**
- `Δ = 15` (`0.5 s`): `test14` **139 / 142 (97.9%)**, 3 missed at Stage 2b, 41 FD clips / 11 ep (`1.07 / min`); `test31` **40 / 42 (95.2%)**, 2 missed at Stage 2b, 12 FD clips / 3 ep (`1.32 / min`).
- `Δ = 0` (exact overlap): `test14` **133 / 142 (93.7%)**, 9 missed (`1` static gate, `8` Stage 2b), 47 FD clips / 11 ep (`0.88 / min`); `test31` **40 / 42 (95.2%)**, 2 missed at Stage 2b, 13 FD clips / 4 ep (`1.39 / min`).

### 3.3 Stage 1 Detection-Delay / Tolerance Breakdown

| Split | Events | Already Armed at Onset | Covered by Lookback / Near | Missed at S1 / Gate |
|---|---:|---:|---:|---:|
| `test14_attacks` | 132 | 128 | 4 | 0 |
| `test14_normal_mixed` | 10 | 10 | 0 | 0 |
| `test31` | 42 | 41 | 1 | 0 |

### 3.4 End-to-End TensorRT Latency (`384x640` FP16 on RTX 3090)

| Split | Stage 1 ms/scan (med / p95) | Stage 2a ms/frame (med / p95) | Stage 2b ms/clip (med / p95) |
|---|---|---|---|
| `test14` | 9.57 / 18.25 | 9.93 / 13.06 | 13.75 / 20.28 |
| `test31` | 8.38 / 11.34 | 10.10 / 13.11 | 13.78 / 21.79 |
| `test_confuser` | 14.51 / 19.59 | 8.48 / 16.59 | 10.90 / 15.42 |
| `stress_put_down_table` | 8.64 / 14.69 | 9.84 / 12.91 | 13.83 / 21.35 |

---

## 4. Key Findings & Error Diagnosis

1. **Event-level catch is 98.6% on `test14` (140/142) and 95.2% on `test31` (40/42)**, with **zero** events missed by Stage 1, the static gate, or the hand gate at `Δ = 30` frames. All 4 missed events (`030` ev 11, `035` ev 5, `test31` ev 7 & 32) reached Stage 2b and scored below `normal_q99`.
2. **Static gate eliminated 72.7% (16/22) of Stage 1 false detections on `test_confuser` before Stage 2a**, blocking 16 single-frame false alarms from ever running pose extraction. Only 2 of 10 confuser takes triggered end-to-end alarms (`052_wallet_strike` 1 ep / 9 clips, `054_pen_strike` 2 ep / 18 clips — when Stage 1 mistook a moving wallet/pen for a knife during a strike motion); **8/10 confuser takes had 0 false alarms** (`0.43 FA/min` overall).
3. **Hand gate triggered 0 false drops on held-knife takes** (`0 / 2,181` clips dropped on `test14 + test31`), while on `stress_put_down_table` it dropped all 10 off-hand / no-person clips (`5 far`, `5 no_person`) as intended.
4. **End-to-end normal-action false-detect rate is `0.96 FA/min` on `test14` and `1.56 FA/min` on `test31`**, lower than Stage 2-only (`1.44` / `2.51 FA/min`) because Stage 1 + gates keep the pipeline idle when no moving knife is visible.

---

## 5. What Was Not Checked

- Live webcam / multi-threaded wall-clock queue lag (`ProductionHierarchicalPipeline` uses live wall-clock threads; this benchmark used a deterministic 30 FPS virtual clock for exact reproducibility).
- Edge PC (RTX 3050) / Jetson AGX Orin end-to-end latency.
- PyTorch eager end-to-end replay (Stage 2b PyTorch vs TensorRT parity was previously verified in `reports/MODIFICATION_REPORT_STAGE2_FRAME_RELABEL.md`).
- `042_put_down_table` is a stress test for the gates only, not a clean Stage 2 test (its normal skeletons were in Stage 2 training).

---

## 6. Files

- Benchmark script: `scripts/bench_full_pipeline_e2e.py`
- Benchmark JSON output: `results/e2e_benchmark/e2e_relabel_v1_trt.json`, `results/e2e_benchmark/e2e_relabel_v1_trt_trackgate.json`
- This report: `reports/MODIFICATION_REPORT_E2E_PIPELINE_BENCHMARK.md`

---

## 7. Before vs. After: Per-Track 3-Hit `WeaponMotionGate` (`max_move=6.0`, `arm_hits=3`)

```powershell
.venv\Scripts\python.exe scripts/bench_full_pipeline_e2e.py --selftest
.venv\Scripts\python.exe src/inference_production_pipeline.py --dry-run --backend tensorrt
.venv\Scripts\python.exe -u scripts/bench_full_pipeline_e2e.py --device cuda:0 --backend tensorrt --out results/e2e_benchmark/e2e_relabel_v1_trt_trackgate.json
```

| Split | Gate Version | S1 Dets | Discarded Before 2a (`static / first / still / unconf`) | Armed Ep | Clips -> 2a | Ev Caught (`Δ=30`) | FD Clips / Ep (`FA/min`) |
|---|---|---:|---|---:|---:|---|---:|
| `test14` (all) | Flat 2-hit (`v1`) | 988 | 45 (`5 / 32 / 8 / —`) | 21 | 1,533 | 140/142 (98.6%) | 37 / 9 (0.96) |
| `test14` (all) | **Track 3-hit (`v2`)** | 988 | **60** (`6 / 33 / 4 / 17`) | 20 | 1,498 | **140/142 (98.6%)** | 36 / 10 (1.07) |
| `test31` | Flat 2-hit (`v1`) | 476 | 14 (`12 / 1 / 1 / —`) | 1 | 648 | 40/42 (95.2%) | 12 / 3 (1.56) |
| `test31` | **Track 3-hit (`v2`)** | 476 | 12 (`10 / 1 / 1 / 0`) | 1 | 648 | **40/42 (95.2%)** | 12 / 3 (1.56) |
| `test_confuser` | Flat 2-hit (`v1`) | 22 | 16 (`0 / 16 / 0 / —`) | 4 | 45 | — | 27 / 3 (0.43, 8/10 clean) |
| `test_confuser` | **Track 3-hit (`v2`)** | 22 | **22** (`0 / 17 / 0 / 5`) | **0** | **0** | — | **0 / 0 (0.00, 10/10 clean)** |
| `042_put_down_table` *(sep.)* | Flat 2-hit (`v1`) | 114 | 19 (`6 / 13 / 0 / —`) | 11 | 244 | — | 0 / 0 (0.00) |
| `042_put_down_table` *(sep.)* | **Track 3-hit (`v2`)** | 114 | **34** (`6 / 15 / 0 / 13`) | **9** | **197** | — | **0 / 0 (0.00)** |

- **Takeaway:** Upgrading to per-track 3-hit arming with `max_move=6.0` eliminated **all 3** `test_confuser` false-alarm episodes (`27 -> 0` FD clips, `45 -> 0` Stage 2a clips, `10/10` clean takes) with **zero loss** in real knife attack event catch (`140/142` on `test14`, `40/42` on `test31`). Note: `test14` had 1 less armed episode (`21 -> 20`) which split 1 existing `027` FD window into 2 smaller episodes (`FD clips 37 -> 36`, `ep 9 -> 10`).

---

## 8. Before vs. After: Production Direct TensorRT + CUDA Graph (`TRTCudaGraphRunner`)

Wired [`src/trt_runner.py`](../src/trt_runner.py) (`use_cuda_graph=True` default) directly into Stage 1, Stage 2a (+ direct `BYTETracker`), and Stage 2b (`relabel_v1`), bypassing Ultralytics `AutoBackend` per-call overhead and eliminating per-layer CPU launch overhead.

```powershell
.venv\Scripts\python.exe -u scripts/bench_full_pipeline_e2e.py --device cuda:0 --backend tensorrt --out results/e2e_benchmark/e2e_relabel_v1_trt_cudagraph.json
```

| Split | Event Catch (`Δ=30`) | FD Clips / Ep | S1 Med / p95 (`Pre -> Graph`, Speedup) | S2a Med / p95 (`Pre -> Graph`, Speedup) | S2b Med / p95 (`Pre -> Graph`, Speedup) |
|---|---|---|---:|---:|---:|
| `test14_attacks` | `130/132 -> 130/132` (exact) | `7/4 -> 7/4` | `9.84/18.57 -> 6.41/15.40` (**1.54×**) | `9.81/12.97 -> 6.28/12.12` (**1.56×**) | `13.58/19.75 -> 11.15/21.21` (**1.22×**) |
| `test14_normal_mixed` | `10/10 -> 10/10` (exact) | `29/6 -> 29/6` | `10.44/18.25 -> 6.22/16.79` (**1.68×**) | `9.82/13.02 -> 6.02/11.67` (**1.63×**) | `13.45/19.96 -> 10.83/19.33` (**1.24×**) |
| `test31` | `40/42 -> 40/42` (exact) | `12/3 -> 12/3` | `8.27/11.46 -> 7.21/13.71` (**1.15×**) | `10.09/13.21 -> 6.64/14.64` (**1.52×**) | `13.68/20.84 -> 13.28/22.40` (**1.03×**) |
| `test_confuser` | — (`10/10` clean) | `0/0 -> 0/0` | `14.67/20.72 -> 6.04/19.64` (**2.43×**) | — | — |
| `042_put_down_table` | — (normal only) | `0/0 -> 0/0` | `9.08/16.89 -> 5.79/16.26` (**1.57×**) | `9.57/13.45 -> 5.32/10.47` (**1.80×**) | `12.67/19.15 -> 9.58/20.56` (**1.32×**) |

- **Takeaway:** **100% exact parity** on every detection, gate verdict, event catch, and false detect across all 48,435 frames (`24` takes), while cutting real E2E median latency by **1.5×–2.4×** on Stage 1/2a and **1.2×–1.3×** on Stage 2b (pure-GPU Stage 1/2a/2b TRT forward sped up **2.20× / 2.12× / 1.84×**). Output saved to `results/e2e_benchmark/e2e_relabel_v1_trt_cudagraph.json`.
