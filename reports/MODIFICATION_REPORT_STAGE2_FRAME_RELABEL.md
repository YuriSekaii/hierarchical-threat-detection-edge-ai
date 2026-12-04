# Modification Report: Frame-Exact Stage 2 Real Dataset Relabeling & Retraining (2026-12-04)

**Status: dataset relabeled, audited, benchmarked before & after retraining, and `exp_relabel_v1:output_blend` (seed 1, calibrated at `normal_q99`) promoted as the new default Stage 2b baseline (`relabel_v1`) with ONNX + TensorRT FP16 engines exported to `weights/` (no legacy shipped weights in `weights/` or recordings in `data/lab_recordings/` were modified).**

---

## 1. Question & Labeling Specification

Previous Stage 2 training and evaluation used coarse clip cuts (`1.7 s` around wrist-speed peaks) and a `GUARD = 30` frame blindspot around strikes, plus inconsistent labeling of violent-looking normal actions (arm stretches, low swings) and missed strikes inside normal/between-strike segments.

We relabeled **all real Stage 2 datasets** (271 short clips + 87 active lab takes = 358 items; simulated datasets skipped per project owner) using 100% AI eye inspection (RGB + 17-joint COCO skeleton overlay + per-frame torso-normalized skeleton coordinate/speed tables) and a two-pass model cross-check audit.

**Exact `[clear_start, violent_end]` 50-frame window rule** (`w_end = w_start + 49`, inclusive):
- **Violent (`y = 1`)** iff there exists a violent interval `[c0, c1]` (`is_violent == 1`) such that `w_end >= c0 and w_start <= c1`.
- **Non-Violent (`y = 0`)** otherwise (no `GUARD` dropping):
  - Normal-only windows (`[0..24]`, `[56..105]`) -> `0`
  - Preparatory-only windows (`[25..34]`, `w_end <= 34`) -> `0`
  - Overlap at onset (`[25..35+]`), middle (`[35..54-]`), or tail (`[35..55+]`) -> `1`
  - Post-action windows (`[56+]`) -> `0`
- `is_violent = 1` includes `knife_attack`, `object_strike` (phone/pen/wallet/remote strikes), and `violent_lookalike` (wide arm stretches/circles, wood chopping, aggressive swings/kicks that visually look violent from pose).

---

## 2. What Was Run

```powershell
# Step 1: Manifest & contact sheets (271 short clips + 87 lab takes, 0 frame mismatches)
.venv\Scripts\python.exe scripts/stage2_relabel_sheets.py --selftest
.venv\Scripts\python.exe scripts/stage2_relabel_sheets.py short_sheets
.venv\Scripts\python.exe scripts/stage2_relabel_sheets.py lab_overview

# Step 2: Pass-1 AI eye-check (short clips -> lab overview -> 601 candidate strips -> 1-frame boundary lock)
#         via run_workflow (wf_short_clips.py, wf_short_refine.py, wf_lab_overview.py, wf_lab_candidates.py, wf_lab_refine.py)

# Step 3: Pass-2 model cross-check (sim3 + exp_segments_all across 14,712 windows) + RGB+Skeleton+Coord audit (594 flags)
.venv\Scripts\python.exe scripts/stage2_relabel_crosscheck.py scan --device cuda:0
.venv\Scripts\python.exe scripts/stage2_relabel_sheets.py flagged_strips --flags results/stage2_relabel/flags_for_audit.json --out-index results/stage2_relabel/flagged_strips_index.json
#         via run_workflow (wf_pass2_audit.py, 2 waves x 15 batches)
.venv\Scripts\python.exe scripts/stage2_relabel_crosscheck.py apply --audit results/stage2_relabel/pass2_audit.json

# Step 4: Selftest, Benchmark 1 (before retrain), 3-model retrain (3 seeds), Benchmark 2 (after retrain)
.venv\Scripts\python.exe scripts/stage2_relabel_bench.py --selftest
.venv\Scripts\python.exe scripts/stage2_relabel_bench.py bench_before --device cuda:0
.venv\Scripts\python.exe scripts/stage2_relabel_bench.py train_and_bench --device cuda:0 --seeds 1,2,3 --steps 1200
```

---

## 3. Relabeling & Pass-2 Audit Summary

- **Pass 1** produced 967 violent intervals + 64 normal-only clips/takes across all 358 items (`142 unsure`, `169` events inside normal-labeled lab takes).
- **Pass-2 Cross-Check** ran `sim3` and `exp_segments_all` over all **14,712** valid 50-frame sliding windows (`stride=10`) and flagged **594** items (`263 model_low_ai_violent`, `149 model_high_ai_normal`, `142 ai_unsure`, `40 normal_take_check`).
- **Pass-2 Audit** (with RGB + 17-joint skeleton overlay + normalized wrist coordinates/speeds) applied **21 additions**, **63 boundary adjustments**, and **135 removals** (cutting false normal-take events from 169 to 52 — leaving only genuine wide stretches/swings — and `unsure` from 142 to 6).

| Dataset | Split(s) | Violent Events | Normal-Only Clips/Takes |
|---|---|---|---|
| `Cut-Down` | `train` | 47 | 0 |
| `Stab` | `train` | 28 | 0 |
| `Thrust` | `train` | 42 | 1 |
| `Validate/With_Coat` (`Cut_Down, Stab, Thrust`) | `train` | 48 | 0 |
| `Validate/Without_Coat` (`Cut_Down, Stab, Thrust`) | `train` | 56 | 2 |
| `Validate/OOD` (44 matched with XML) | `train` | 10 (`violent_lookalike`) | 38 |
| `False_Detected_Clip` | `train` | 0 | 5 |
| `lab_2026-10-31` | `train`, `test31` | 42 (`test31`) | 1 (`001_floor_markers`) |
| `lab_2026-11-05` | `train`, `cal` | 288 | 0 |
| `lab_2026-11-14` | `train`, `cal`, `test14`, `test_confuser` | 292 | 29 |
| **Total (`data/stage2_relabel/intervals.csv`)** | `train=507, cal=107, test14=142, test31=42, test_confuser=55` | **853** (`692 knife_attack`, `89 object_strike`, `72 violent_lookalike`) | **76** |

Remaining flagged items recorded in `data/stage2_relabel/disagreements_and_unsure.csv`: **573** rows (`350 train`, `103 cal`, `60 test14`, `41 test_confuser`, `19 test31`; `6` final `keep_unsure`).

---

## 4. Benchmark 1 (Before Retrain) vs. Benchmark 2 (After Retrain)

Evaluated on exact `[clear_start, violent_end]` window labels (`stride=10`, no `GUARD` dropping):
- `test14`: 1,976 windows (854 violent, 1,122 normal), 142 violent events
- `test31`: 649 windows (290 violent, 359 normal), 41 violent events (1 event at clip tail had <40 valid frames in any window)
- `test_confuser`: 1,155 windows (395 violent, 760 normal), 54 violent events (1 event at clip tail)

Training (`exp_relabel_v1`, 3-model recipe: ST-GCN `t3`, PoseConv3D `t1`, RKD-distilled PoseConv3D `t2`, mean of seeds 1–3, `1,200` steps) used **14,559 windows** strictly from `split == "train"` (`normal: 6112, thrust: 3295, stab: 1593, cut_down: 1714, slash: 50, swing: 471, combo: 1324`), with boundary-aware positive & hard-negative sampling.

### Window-Level & Event-Level Comparison (`normal_q99` / `best_f1_cal` calibrated on `cal`)

| Model | Split | Window AUC | `normal_q99` P / R / F1 | `normal_q99` Ev Caught / FA | `best_f1_cal` P / R / F1 | `best_f1_cal` preFP / postFP |
|---|---|---|---|---|---|---|
| `live_cascade_shipped` | `test14` | 0.493 | 0.185 / 0.006 / 0.011 *(shipped)* | 4/142, 11 FA | — | — |
| `sim3` *(shipped)* | `test14` | 0.713 | 0.761 / 0.063 / 0.117 | 35/142, 7 FA | 0.617 / 0.685 / 0.649 | 0.604 / 0.381 |
| `exp_segments_clips:output_blend` | `test14` | 0.908 | 0.944 / 0.276 / 0.427 | 87/142, 6 FA | 0.806 / 0.804 / 0.805 | 0.250 / 0.164 |
| `exp_segments_all:output_blend` | `test14` | 0.855 | 0.883 / 0.488 / 0.629 | 111/142, 13 FA | 0.702 / 0.817 / 0.755 | 0.667 / 0.358 |
| **`exp_relabel_v1:output_blend` (3-seed)** | **`test14`** | **0.943** | **0.918 / 0.697 / 0.792** | **128.0/142, 7.7 FA** | **0.832 / 0.878 / 0.854** | **0.146 / 0.157** |
| `exp_relabel_v1:rmd_blend` (3-seed) | `test14` | 0.939 | 0.905 / 0.704 / 0.791 | 129.0/142, 10.0 FA | 0.835 / 0.861 / 0.848 | 0.160 / 0.149 |
| `sim3` *(shipped)* | `test31` | 0.747 | 1.000 / 0.007 / 0.014 | 2/41, 0 FA | 0.778 / 0.569 / 0.657 | 0.500 / 0.200 |
| `exp_segments_clips:output_blend` | `test31` | 0.893 | 0.938 / 0.262 / 0.410 | 26/41, 4 FA | 0.871 / 0.607 / 0.715 | 0.250 / 0.111 |
| `exp_segments_all:output_blend` | `test31` | 0.840 | 0.962 / 0.438 / 0.602 | 32/41, 3 FA | 0.875 / 0.700 / 0.778 | 0.688 / 0.089 |
| **`exp_relabel_v1:output_blend` (3-seed)** | **`test31`** | **0.963** | **0.956 / 0.616 / 0.749** | **39.0/41, 4.0 FA** | **0.914 / 0.828 / 0.869** | **0.125 / 0.044** |
| `exp_relabel_v1:rmd_blend` (3-seed) | `test31` | 0.936 | 0.943 / 0.599 / 0.732 | 35.7/41, 3.3 FA | 0.899 / 0.763 / 0.825 | 0.125 / 0.052 |
| `sim3` *(shipped)* | `test_confuser` | 0.854 | 0.242 / 0.020 / 0.037 | 6/54, 9 FA | 0.674 / 0.802 / 0.733 | 0.545 / 0.552 |
| `exp_segments_clips:output_blend` | `test_confuser` | 0.963 | 0.960 / 0.359 / 0.523 | 35/54, 4 FA | 0.821 / 0.904 / 0.860 | 0.545 / 0.241 |
| `exp_segments_all:output_blend` | `test_confuser` | 0.972 | 0.969 / 0.623 / 0.758 | 47/54, 3 FA | 0.785 / 0.932 / 0.852 | 0.636 / 0.345 |
| **`exp_relabel_v1:output_blend` (3-seed)** | **`test_confuser`** | **0.983** | **0.943 / 0.799 / 0.865** | **51.0/54, 6.3 FA** | **0.877 / 0.928 / 0.902** | **0.636 / 0.241** |
| `exp_relabel_v1:rmd_blend` (3-seed) | `test_confuser` | 0.973 | 0.917 / 0.792 / 0.849 | 50.7/54, 8.0 FA | 0.845 / 0.910 / 0.876 | 0.545 / 0.299 |

### Key Findings
1. **Fixing the labels alone** (`bench_before`) exposed that `exp_segments_clips` (real lab data only) already achieved `0.908` / `0.893` / `0.963` Window AUC, outperforming `exp_segments_all` (`0.855` / `0.840` on `test14`/`test31`), while `sim3` (`0.713`/`0.747`) and `live_cascade_shipped` (`~0.50`) struggled on real lab windows.
2. **Retraining on the frame-exact relabeled data (`exp_relabel_v1:output_blend`)** boosted Window AUC to **0.943 (`test14`)**, **0.963 (`test31`)**, and **0.983 (`test_confuser`)**, and raised `normal_q99` Window F1 from `0.427` -> **0.792** (`test14`) and `0.410` -> **0.749** (`test31`), catching **128/142** and **39/41** violent events.
3. **Boundary-aware hard-negative sampling** cut `best_f1_cal` pre-onset false-positive rate (`preFP`) from `0.250–0.688` down to **0.146 (`test14`)** and **0.125 (`test31`)**, and post-end `postFP` down to **0.157 (`test14`)** and **0.044 (`test31`)**.

---

## 5. What Was Not Checked

- **Simulated datasets** (`Simulated`, `Simulated_v2`, `exp_A_old`, `exp_H_all`) were intentionally skipped per user request.
- Two `Validate/OOD` videos (`clip_1772784650784.mp4`, `clip_1772784689752.mp4`) have no XML skeleton files and were excluded.
- The 522 Pass-1 violent events where existing Stage 2 models agreed (`>= 2.0` torso/s wrist speed, `high` confidence) were not re-audited with skeleton overlays in Pass 2.
- End-to-end Stage 1 + Stage 2a + Stage 2b TensorRT integration on live video/webcam (live camera feed) and Edge PC (RTX 3050) / Jetson AGX Orin latency were not run in this step (pipeline `--dry-run` with synthetic frames passed on both TensorRT and PyTorch backends).

---

## 6. Baseline Promotion (`relabel_v1`) & PyTorch vs. TensorRT FP16 Parity

Promoted `exp_relabel_v1:output_blend` (seed 1, `normal_q99` threshold `2.3663` on `cal` standardized logits) as the default Stage 2b baseline (`--stage2-models relabel_v1`):

```powershell
.venv\Scripts\python.exe scripts/stage2_relabel_bench.py deploy --device cuda:0
```

| Backend | Split | Window AUC | `normal_q99` P / R / F1 | TP / FP | Ev Caught / FA | Max \|PT - TRT\| Prob Diff | Median / p95 Clip (ms) |
|---|---|---|---|---|---|---|---|
| PyTorch Eager | `test14` | 0.9447 | 0.9185 / 0.7260 / 0.8110 | 620 / 55 | 128/142, 9 FA | — | 10.85 / 11.31 |
| TensorRT FP16 | `test14` | 0.9447 | 0.9184 / 0.7248 / 0.8102 | 619 / 55 | 128/142, 9 FA | 0.000691 | 3.84 / 4.39 |
| PyTorch Eager | `test31` | 0.9641 | 0.9444 / 0.6448 / 0.7664 | 187 / 11 | 40/41, 5 FA | — | 10.93 / 11.31 |
| TensorRT FP16 | `test31` | 0.9641 | 0.9444 / 0.6448 / 0.7664 | 187 / 11 | 40/41, 5 FA | 0.000511 | 3.83 / 4.27 |
| PyTorch Eager | `test_confuser` | 0.9782 | 0.9222 / 0.8101 / 0.8625 | 320 / 27 | 51/54, 6 FA | — | 10.91 / 11.42 |
| TensorRT FP16 | `test_confuser` | 0.9782 | 0.9222 / 0.8101 / 0.8625 | 320 / 27 | 51/54, 6 FA | 0.000569 | 3.83 / 4.27 |

- PyTorch `Stage2bStaircaseEngine` matched `bench_after.json` seed-1 `output_blend` `normal_q99` TP/FP/TN/FN identically across all 3 splits.
- Legacy sets (`live`, `sim`, `sim3`) remain selectable via `--stage2-models`.

---

## 7. Files

- Labels & audit logs: `data/stage2_relabel/intervals.csv`, `data/stage2_relabel/disagreements_and_unsure.csv`
- Scripts & runtime: `scripts/stage2_relabel_sheets.py`, `scripts/stage2_relabel_crosscheck.py`, `scripts/stage2_relabel_bench.py`, `scripts/export_onnx_models.py`, `models/ensemble_super.py`, `src/stage2b_staircase.py`, `src/inference_production_pipeline.py`, `src/debug_stage2_tracer.py`, `run_webcam_tensorrt.bat`, `run_webcam_pytorch.bat`, `tests/test_stage2_blend.py`
- Benchmark JSONs: `results/stage2_relabel/bench_before.json`, `results/stage2_relabel/bench_after.json`, `results/stage2_relabel/deploy_parity.json`
- Deployed weights/blueprints/engines (local, not committed): `weights/{poseconv3d_tier3_relabel_v1,poseconv3d_dt3_relabel_v1,stgcn_relabel_v1}.{pth,onnx,engine}`, `weights/reference_data_{poseconv3d_tier3_relabel_v1,poseconv3d_dt3_relabel_v1,stgcn_relabel_v1}.pt`, `results/train_sim/exp_relabel_v1/{t1,t2,t3}_s1.{pth,pt}`
