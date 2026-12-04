# Knife-Attack Detection on Edge GPUs: Final Project Summary (Jan to Dec 2026)

This final summary covers the entire project from **January 2026 to December 4, 2026** (198 commits), built from all 28 `.md` reports in `reports/` plus the Jan–Sep archived reports and ground-truth logs distilled in `reports/PROJECT_SUMMARY_FOR_ADVISOR.md`. `PROJECT_SUMMARY_FOR_ADVISOR.md` is preserved as the Nov 13 milestone snapshot.

**Goal:** raise an alarm when a person attacks with a knife, in real time, on an edge GPU.

**Final Production System (Dec 4, 2026 baseline, all TensorRT FP16 at `384x640`):**
- **Stage 1 (`stage1_yolo26n_kd26x_fp16.engine`, `conf=0.22`, `nms_iou=0.50`, 3.0 FPS scan):** YOLO26x-distilled YOLO26n detector (`hand_grip_knife`, `knife`, `phone` -> filtered to knife classes).
- **Weapon Plausibility Gates:** per-track 3-hit `WeaponMotionGate` (`min_move=0.15`, `max_move=6.0`, `arm_hits=3`, `static_hits=3`) before Stage 2a + `weapon_in_hand` (`max_dist=0.5` torso lengths) before Stage 2b.
- **Stage 2a (`yolo26n-pose_kd26x_fp16.engine` + ByteTrack):** YOLO26x-distilled YOLO26n-pose extracting 17 COCO keypoints over 50-frame sliding windows (`stride=10`, torso-scale normalized).
- **Stage 2b (`relabel_v1` 3-model output blend: `poseconv3d_tier3_relabel_v1.engine`, `poseconv3d_dt3_relabel_v1.engine`, `stgcn_relabel_v1.engine`, calibrated at `normal_q99 = 2.3663`):** decides whether the pose sequence is violent.

**Seven-phase arc:**
1. Build an initial prototype (Jan to Sep).
2. Make it fast with TensorRT at `384x640` (Sep).
3. Run it on the real lab camera and fix pipeline bugs (Oct).
4. Diagnose why Stage 2 failed on the live camera (Oct 31 to Nov 12).
5. Overhaul Stage 1 data, labels, optimizer, and knowledge distillation (Nov 13 to Nov 26).
6. Compress and benchmark across real edge GPUs, promoting `YOLO26n kd26x FP16` (Nov 27 to Dec 1).
7. Relabel all real Stage 2 data frame-exact, upgrade to per-track 3-hit gating, and verify end-to-end on raw `.avi` video (Dec 4).

### Headline Final Results (Dec 4, 2026 Baseline)

| Component | Key Accuracy / Quality Metric | Speed / Footprint |
|---|---|---|
| **Stage 1** (`stage1_yolo26n_kd26x_fp16 @0.22`) | GT 715-img F1 **74.91%** (R 84.58%, P 67.22%, 18 OOD FP vs `26s` 69.24% F1 / 52 OOD FP); Lab Knife Mean **40.84%** (highest tested); Phone 050 FA **1.80%** | RTX 3050: **1.32 ms** Graph (`2.84 ms` normal); AGX Orin `MODE_50W`: **2.21 ms** Graph (`3.51 ms` normal, 6.75 MB) |
| **Stage 2a** (`yolo26n-pose_kd26x_fp16`) | Downstream Val-72 F1 **83.33%** (+5.91% vs `26s-pose`); All-145 F1 **74.12%**; Take 002 drift **5.62 px** vs `26x-pose` oracle | RTX 3050: **1.41 ms** Graph (`3.01 ms` normal); AGX Orin `MODE_50W`: **2.40 ms** Graph (`3.96 ms` normal, 8.05 MB) |
| **Stage 2b** (`relabel_v1` TensorRT FP16) | Window AUC **0.9447** (`test14`) / **0.9641** (`test31`) / **0.9782** (`test_confuser`); `normal_q99` F1 **0.8102 / 0.7664 / 0.8625**; max \|PT − TRT\| `0.000691` | RTX 3090: **3.83–3.84 ms**/clip; AGX Orin `MODE_50W`: **0.70–2.23 ms** Graph (`0.81–3.01 ms` normal) |
| **Full Raw-Video E2E** (`relabel_v1` + Track 3-hit gate, `Δ=30` frames / 1.0 s) | `test14` **140/142 (98.6%, 1.07 FA/min)**; `test31` **40/42 (95.2%, 1.56 FA/min)**; `test_confuser` **0/10 takes alarmed (0.00 FA/min, 22/22 S1 hits blocked)**; `042_put_down_table` **0 alarms** | Combined 3-stage pure-GPU budget on AGX Orin `MODE_50W`: **5.31–6.84 ms** CUDA Graph (**146–188 FPS**), **8.28–10.48 ms** normal (**95–121 FPS**) |

---

## 1. Timeline (Jan 27 to Dec 4, 2026)

| Date (2026) | Phase | What happened |
|---|---|---|
| Jan 27 to Feb 2 | Initial Stage 1 | Plain YOLO26s (believed distilled from YOLO26x) reached 86.9% F1 @640; 23 P2-head attempts failed (`reg_max` 1 vs 16). |
| Sep 4 to 8 | Initial Stage 2 | ST-GCN with k-NN vs Mahalanobis; k-NN selected as starting baseline. |
| Sep 16 to 17 | Stage 2 search | 14 versions (v1.00–v3.10): JPEG buffer, torso-scale norm, `384x640`, ByteTrack, 4 OOD gates (RMD 0.917), 5 backbones, 3-model ensemble (0.971). |
| Sep 16 to 18 | Stage 1 search | Literature review + 5 alternatives tested (v4.10–v4.50: Sa2VA-7B, Grounding DINO, DINOv2 HOI, depth filter, greedy NMS); YOLO26s kept. |
| Sep 17 to 18 | Stage 2 cascade | PoseConv3D downscaling (Tier 3 598k params), RKD distillation, 3-model ensemble (1.000 on Val), Staircase Cascade v5.10 (34.8 FPS). |
| Sep 19 to 21 | TensorRT & packaging | Modular pipeline v5.20, TensorRT v6.00 FP16 `384x640` engines (Stage 1 `3.86 ms`), cross-platform launchers. |
| Oct 8 to 22 | Live lab camera | Camera hot-swap (`10–12 s -> 0.14 s`), OpenCV UI (`15.1 -> 30 FPS`), debug tracer uncovered double-normalization bug (`6 -> 19` heatmap cells). |
| Oct 31 to Nov 5 | Live fixes & sim data | Weapon gates, catch-up mode + ByteTrack fix (`34.0 -> 11.5 ms`, 0 skipped frames), skeleton simulator, `sim` / `sim3` (15.3/31 on Take 002, 0 FA), 29 Nov 5 lab takes. |
| Nov 7 to 12 | Root-cause diagnosis | Motion editor + OpenSim body filter; uncovered why 1.000 F1 was an artifact (Cut-Down-only loader, test-tuned thresholds, cross-camera split, `rmd_reference` bug). |
| Nov 13 to 15 | Stage 2 normals & segments | OpenSim 8-yaw re-filming failed (AUC 0.330); Nov 14 recording (179-take plan, real `train_normal` + `test_*` + confusers); `cut_segments.py` + 3-day clip retrain reached AUC `0.813` on unseen `test14`. |
| Nov 13 to 26 | Stage 1 overhaul | Phone-negative collapse; literature review; found `0.25x` scale artifact, unused teacher, Ultralytics 8.4.6 vs 8.4.9 optimizer bug, incomplete GT labels (`GTv2`), KD `one2one` duplicate-box bug (fixed by `nms_iou=0.50`); built `lab_stage1_gt` + visibility targets + audited `lab_gt_clean` -> `kdgtclean` baseline. |
| Nov 27 to Dec 1 | Edge compression & benchmarks | Literature review + 12-phase benchmark across RTX 3090 (`B=10` proxy), RTX 3050 (31 models), and Jetson AGX Orin 64 GB (34 models); CUDA Graph discovery; promoted **`YOLO26n kd26x FP16`** for Stage 1 & Stage 2a. |
| Dec 4 | Frame-exact Stage 2 & E2E | AI + Pass-2 cross-check frame-exact relabeling of 358 real items (`intervals.csv`) -> **`relabel_v1`** baseline; per-track 3-hit `WeaponMotionGate` (`max_move=6.0`); full raw-video TensorRT E2E benchmark (`98.6%` `test14`, `95.2%` `test31`, `0/10` confuser FA). |

---

## 2. Phases 1–4 Recap: Initial Prototype, TensorRT & Live-Camera Reality Check (Jan to Nov 12)

*(Summarized from `PROJECT_SUMMARY_FOR_ADVISOR.md`, with later audit corrections noted at the end.)*

- **Jan–Sep Stage 1 & 2 Prototype:** On the original 715-image test set (240 boxes, IoU 0.20), the initial Stage 1 `YOLO26s` reached **86.9% F1** (89.8% P, 84.2% R, 23 FP, 11.0 ms @640), beating the `YOLO26x` teacher (73.7% F1, 15.3 ms). All 23 P2-head attempts failed (`0.05–0.81` F1) due to a `reg_max` 1 vs 16 mismatch. Five alternative Stage 1 architectures tested in Sep (Sa2VA-7B 35.3% F1 / 1,911 ms; Grounding DINO 30.5% / 186 ms; DINOv2 hand-contact 84.1% / 33.9 ms; depth filter 86.1% / 113 ms; greedy NMS 82.3%) were rejected. In Stage 2, 14 versions (v1.00–v3.10) reduced frame-buffer RAM by 95.5% (`1,055 -> 47 MB`), eliminated ByteTrack ID swaps (`15 -> 0`), added RMD OOD gating (`0.917` F1), and combined ST-GCN + CTR-GCN + PoseConv3D (`0.971` F1 -> `1.000` with Tier 3 598k-param PoseConv3D; Staircase Cascade v5.10 hit **34.8 FPS** with 77.9% early exit and 3.07 ms median latency).
- **Sep TensorRT & Oct Live-Camera Fixes:** Converting to TensorRT FP16 at `384x640` cut Stage 1 to `3.86 ms` (62 MiB) and 1,200-frame 1080p buffer RAM from `7,464 -> 188 MB`, while Stage 1 F1 at `384x640` was `76.4%`. Running on the Edge PC (RTX 3050 + lab camera) fixed camera discovery (`10–12 s -> 0.14 s`), OpenCV display (`15.1 -> 30 FPS` via `timeBeginPeriod(1)` + ROI blending), a double-normalization heatmap bug (`6 -> 19` body cells), default BoT-SORT -> ByteTrack (`34.0 -> 11.5 ms` pose/frame), catch-up striding (`163 -> 0` dropped frames, lag `25/73 -> 0/5`), and initial static/hand weapon gates.
- **Oct 31–Nov 12 Live Failure Diagnosis:** Despite a clean pipeline, Stage 2 caught **0/23** live lab attacks and **1/31** on Take 002 (per-tier AUC `0.55 / 0.74 / 0.49`). The `1.000` F1 was an artifact of three bugs: (1) the `Validate` loader read only `Cut-Down` (skipping 39 Thrust and 32 Stab clips; full live-style validation was Thrust 16/39, Stab 26/32, Cut-Down 29/33), (2) cascade thresholds were tuned on the same 77 videos, and (3) normal clips were 360x640 internet videos while attacks were 2560x1600 lab clips. Simulated data (`sim` 14/31, `sim3` 15.3/31 at 0 FA on Take 002; 16/77 vs 9/77 on held-out takes) improved Take 002 but collapsed on `Validate` (`0–2%`), while training on Nov 5 lab attacks alone caught `22–31/31` attacks at the cost of `6.7–10/24` false alarms on normal arm movements (`stretch_arms`, `walk_turn`, `hand_to_head_bend`, `pick_up_from_floor`).

**Important Corrections to the Nov 13 Summary (uncovered in later audits):**
1. **Original "distilled" Stage 1 was plain YOLO26s:** `training/train_yolo_distill.py` loaded and froze `YOLO26x` but never included it in the loss.
2. **Archive cascade threshold sweep:** `champion_multitier_staircase_v5.10.json` searched **19,359** combinations (not 1.25M).
3. **OpenSim body-filter Take 002 figure:** `20.0/31` was at `N=0` (0 Take 002 FA allowed); at the strict calibration bound it was `16.7/31` (sd 3.4) vs `16.3/31` (sd 0.9) for the 6-model `sim3` control.
4. **Critical `rmd_reference` bug:** `scripts/train_stage2_sim.py` computed the RMD background Gaussian over *all* training windows; on 72%-attack lab data this cancelled distances and pushed RMD AUC to `0.25–0.37` until restricted to normal-only windows (`0.767–0.782`).
5. **Unresolved native crash (`0xC0000409`):** A fail-fast crash with no Python traceback occurred once in 12 `sim3` full-pipeline runs on the dev PC (0/8 live runs; did not reproduce in 3 reruns; live pipeline has no auto-restart).

---

## 3. Stage 1 Overhaul: Confusers, Optimizer Bug, Label Audits & Real Distillation (Nov 13 to Nov 26)

### 3.1 Phone False Alarms, Literature Review & the `384x640` Scale Artifact (Nov 13–14)
- **Phone problem:** Shipped `yolo_weapon_distilled.pt` flagged handheld phones (Nov 5 takes 006–009) in **19–61%** of frames @0.45. Retraining with phone frames as background negatives cut phone FPs to `0–5%` but collapsed GT recall (`74.2% -> 37.5%` phone-only, `52.5%` with lab knives).
- **Literature diagnosis (`Edge Knife Detection Literature Review.md`):** YOLO26 uses unmodulated BCE + STAL `one2one` assignment, so handheld background negatives push shared grip features toward 0. Recommended an explicit `phone` class, native `384x640` training, CrossKD, and a 224 px crop classifier (`stage1_cropcls2.pt` behind `shipped @0.25` reached `77.5%` F1 with `1–2%` phone FPs pre-8.4.6, though it failed on remote `056` / 2nd phone `050`).
- **Why `640x640` beat `384x640` (`86.9%` vs `76.4%`):** Sweeping input sizes on 2560x1600 GT images proved all `0.25x` shrink factors (`400x640`, `416x640`, `480x640`, `640x640`) hit `86.1–86.9%` F1, whereas `0.24x` (`384x640`) dropped to `76.4%` and larger sizes (`768x1280` = `64.3%`) did worse. The original 941 images were all 2560x1600 trained at 640, so the model memorized a `0.25x` shrink factor; on the 16:9 lab camera no resize factor helped, so `384x640` TRT was kept.

### 3.2 Three Hidden Root Causes (Nov 14–16)
1. **Unused teacher** (noted above).
2. **Ultralytics `8.4.6` vs `8.4.9` optimizer bug:** With `optimizer=auto`, `8.4.6` used `MuSGD(lr=0.002, muon=0.5, sgd=0.5)` under 10k iterations, whereas `8.4.9` switched to `AdamW` (<10k) and `MuSGD(lr=0.01)` (>10k, 5x lr), causing every retrain to lose ~25 pts recall. Pinning `8.4.6` + `MuSGD(lr=0.002)` reproduced shipped `results.csv` to 5 decimals across all 127 epochs.
3. **Incomplete auto-labels & early stopping:** Original `Ground_Truth_Dataset` had been auto-labeled by an earlier `YOLO26s @0.4`, leaving 361 knife-video frames unlabelled, and the 752-image train set had ~85 unlabelled knives among 302 "negatives". Patience 30 stopped `clean` at epoch 47 (`56.7%` R, `-21 pts` vs 250 epochs). Eye relabeling created `Ground_Truth_Dataset_v2` (`240 -> 342` boxes across 625 imgs; shipped true recall @0.45 was `56.7%`, not `74.2%`) and `orig_v2` (`450 -> 530` boxes).

### 3.3 Lab Ground Truth, Confidence Rules, Miss Analysis & the KD `one2one` Bug (Nov 17–21)
- **`data/lab_stage1_gt`:** Sampled 3,250 test + 3,718 train frames (9,055 hand/person tiles) via 3-voter Haiku (`73%` unanimous) + Opus + human review of 1,480 unsure tiles. Uncovered **730 false positives from a knife-shaped shadow on a white cart** across 26 takes.
- **Confidence-rule sweep (`7,338` rules):** Teacher confirmation failed on the lab camera (`61.8%` P); `weapon_in_hand` (0.5 torso) held precision (`85.8% P / 81.9% R` @0.30); all three bridge/tier3/fuse rule families hit the same ~82.7–82.8 mean F1 ceiling.
- **Miss analysis & critical KD bug (`MODIFICATION_REPORT_STAGE1_MISSES.md`):** On `kdgtNL` (B), 283 misses @0.40 were driven by fast swings (`>=4` box sides/10f: `47.7%` R) and dark backgrounds (`66.5%` R), not small boxes; 3 s weapon hold gave `94.6%` run coverage and 2x wrist-crop added `+2.6 pts` R@P90. Blur/dark augmentation (`lab_gt_aug`) helped plain students and `YOLO26x` teacher (`82.6%` R@P90) but initially looked worse for KD until a Nov 20 audit proved **distilling YOLO26's `one2one` head broke NMS-free suppression** (`127–167` duplicate boxes on already-found knives!). Adding **`nms_iou=0.50`** jumped `kdgtNL` from `79.1%` to **`85.0%` R @ P=90.3%**. Seed noise was measured at `~2.8–2.9 pts` (`121` knives churned).
- **Visibility targets (`MODIFICATION_REPORT_STAGE1_LABEL_RECHECK.md`, `MODIFICATION_REPORT_STAGE1_TARGETS.md`):** Rechecking 878 unlabelled candidates + splitting lab test knives by visibility (dropping 45 duplicate labels + 7 no-knife labels -> **1,437 knives: 925 clear, 209 blurred, 294 hidden, 9 unsure**) confirmed both Stage 1 targets met by `kdgtNL`: **91.9% clear recall** and **95.8% fast-hand precision** @0.20.

### 3.4 Hybrid Training-Set Audit & `kdgtclean` Baseline (Nov 25–26)
- Take-grouped 2-fold OOF + Detect-head TracIn + P3/P4 RoI k-NN triage skipped `81.2%` (`3,589/4,418`) Safe frames and sent 829 Suspect tiles to 7 `/swarm` eye inspectors + human review.
- Fixed 77 frame corruptions, removed 45 `hn_dups`, and caught a systemic bug: phone takes `006/007/009` had **41 handheld phone boxes mislabelled as `knife`** (reassigned to class 2 `phone`), while confirming take `028` held a real knife -> **`lab_gt_clean` (`4,395` train, `350` val)**.
- Retraining produced `kdgtclean` (`YOLO26s`), which was promoted on Nov 26 (`conf=0.20`, `nms_iou=0.50`, `384x640` TRT matching PyTorch at `89.58%` R / `69.24%` F1 on original 715-img GT) before being superseded by `YOLO26n kd26x` on Dec 1.

| Stage 1 Model (`384x640`, NMS 0.50 on retrained) | Lab Clear R (/925) | Lab All R (/1,437) | Lab All P | Lab Fast-Hand P | GTv2 P / R | Orig GT (715 imgs) P / R / F1 |
|---|---|---|---|---|---|---|
| Shipped `yolo_weapon_distilled` (@0.20) | 84.1% | — | 66.2% | 91.1% | 80.3 / 65.5 (@0.25) | 69.6 / 83.8 (@0.25) |
| `labgtL` plain `YOLO26s` (@0.10) | 90.3% | 80.8% | 92.1% | 93.9% | — | — |
| `kdgtNL` KD `YOLO26s` (@0.20) | 91.9% | 83.0% | **95.7%** | **95.8%** | 85.6 / 76.6 | — |
| `kdgtclean` KD `YOLO26s` (@0.20) | **92.4%** | **84.7%** | 94.9% | **95.8%** | 78.2 / 81.6 | 56.43 / **89.58** / 69.24 (TRT) |
| **`stage1_yolo26n_kd26x_fp16` (@0.22, FINAL)** | — | **40.84% Lab Mean** (1.80% Ph050) | — | — | — | **67.22 / 84.58 / 74.91** (18 OOD FP) |

---

## 4. Edge Compression, Super-Teacher Distillation & Multi-Hardware Benchmarks (Nov 27 to Dec 1)

Following `Ampere Edge YOLO Compression Methods.md`, 12 experimental phases tested GPU preprocessing, ModelOpt mixed-precision INT8 PTQ/QAD (Entropy + CrossKD + OSA), DepGraph isomorphic pruning, and `YOLO26x` super-teacher distillation across **RTX 3090** (incl. `B=10` Orin Nano proxy), **Edge PC RTX 3050 6 GB** (TRT `11.4.0.106`, 31 models), and **Jetson AGX Orin 64 GB** (`MODE_50W`, JetPack 5.1.2 / TRT `8.5.2.2`, 34 models).

### 4.1 Key Methodological Findings
1. **GPU letterbox only helps unified memory:** On discrete PCIe GPUs (RTX 3090), H2D copy of full `1920x1440` frames slowed Stage 1 (`8.19 ms` GPU vs `4.46 ms` CPU) -> auto-enabled only on Jetson/Tegra.
2. **INT8 Q/DQ is slower than FP16 on lightweight `B=1` `384x640` models:** Compute-bound scaling was verified on `62.4G`-MAC `YOLO26x` (`10.45 -> 4.33 ms`, **`2.42x`**), and matched `640` Mosaic + `384` close + EMA + `YOLO26x` teacher cured v1 recall loss (`pruned30_v2` FP16 reached `78.91%` GT F1; `int8qad_v2` reached `91.67%` GT R). However, on `YOLO26s` and `YOLO26n`, adding `39–209` Q/DQ Reformat nodes cost more GPU time than INT8 Tensor Cores saved (`0.86–0.97x` on `26s`; `~20–26%` slower than `26n` FP16 on RTX 3050 and AGX Orin).
3. **Stage 2a Pose INT8 PTQ is catastrophic:** `yolo26s-pose_int8ptq` suffered `16.44 px` drift vs `26x-pose` and collapsed downstream Stage 2b Validate-145 F1 (`72.51% -> 21.49%`), rescued only by QAD (`74.56%`).
4. **CUDA Graph discovery:** Windows WDDM (`~2.5 ms`) and Jetson ARM (`1.82–3.37 ms`) CPU enqueue floors masked lightweight model speedups under normal `execute_async_v3`; CUDA Graphs dropped enqueue to `0.02–0.10 ms` and exposed `1.42–1.80x` true GPU speedups.
5. **Why `YOLO26n kd26x FP16` won promotion for BOTH Stage 1 & Stage 2a:** Dropping `YOLO26s -> YOLO26n` cuts MACs by **-74.5%** (Stage 1: `6.71G -> 1.71G`) and **-64.8%** (Stage 2a: `8.72G -> 3.07G`) and shrinks engines by **-55% to -67%** in a clean dense FP16 graph, while `YOLO26x` CrossKD/OSA distillation beats `YOLO26s` on accuracy (distilling `26n-pose` from `26s` hurt accuracy to `76.19%` vs `83.33%` from `26x`). Pruning `26n` another `-23..25%` hit a hard capacity floor (`-12%` Stage 1 GT R, `-8` to `-13%` Stage 2a Val-72 F1).

### 4.2 Accuracy & Cross-Hardware Latency (`384x640`, `B=1` GPU Pure ms)

| Stage / Model Variant | Key Accuracy Metric | Engine MB (Orin / 3050) | RTX 3050 Norm / Graph | AGX Orin `50W` Norm / Graph |
|---|---|---|---|---|
| **S1** `26s` FP16 (`kdgtclean @0.20`) | GT F1 69.24% (89.58% R, 52 OOD); Lab 37.19% | 20.60 / 60.85 | 2.67 / 2.32 ms | 4.38 / 3.13 ms |
| **S1** `26s` INT8 PTQ `@0.22` | GT F1 71.22% (91.25% R, 24 OOD); Lab 37.26% | 12.96 / 26.43 | 4.38 / 2.61 ms | 5.23 / 3.65 ms |
| **S1** `26s` Pruned30 v2 FP16 `@0.20` | GT F1 **78.91%** (84.17% R, 7 OOD); Lab 40.10% | 16.05 / 57.81 | 3.50 / 2.10 ms | 4.18 / 2.95 ms |
| **S1 `26n kd26x` FP16 `@0.22` (PROMOTED)** | GT F1 **74.91%** (84.58% R, 18 OOD); **Lab 40.84%** | **6.75 / 27.28** | 2.84 / **1.32 ms** | 3.51 / **2.21 ms** |
| **S1** `26n` Pruned25 `kd26x` FP16 `@0.20` | GT F1 70.64% (72.92% R — capacity floor) | 6.03 / 27.25 | 2.65 / 1.18 ms | 3.37 / 2.09 ms |
| **S1** `26n kd26x` INT8 QAD `@0.20` | GT F1 73.98% (79.17% R); Lab 39.54% | 4.86 / 11.80 | 3.99 / 1.62 ms | 4.22 / 2.64 ms |
| **S2a** `26s-pose` FP16 | Val-72 F1 77.42% / All-145 72.51% / 4.88 px drift | 22.65 / 69.09 | 3.19 / 2.54 ms | 5.03 / 3.49 ms |
| **S2a** `26s-pose` INT8 PTQ | Val-72 **37.21%** / All-145 **21.49%** / 16.44 px | 14.99 / 34.47 | 4.30 / 2.74 ms | 5.87 / 3.99 ms |
| **S2a** `26s-pose` INT8 QAD | Val-72 81.36% / All-145 74.56% / 5.48 px | 14.95 / 34.16 | 4.17 / 2.67 ms | 5.87 / 3.97 ms |
| **S2a** `26n-pose` stock FP16 | Val-72 78.69% / All-145 72.19% / 6.92 px | 8.05 / 34.11 | 2.98 / 1.40 ms | 3.95 / 2.38 ms |
| **S2a `26n-pose kd26x` FP16 (PROMOTED)** | **Val-72 83.33%** / **All-145 74.12%** / 5.62 px | **8.05 / 34.11** | 3.01 / **1.41 ms** | 3.96 / **2.40 ms** |
| **S2a** `26n-pose kd26x` INT8 QAD | Val-72 81.36% / All-145 73.37% / 5.84 px | 5.44 / 21.02 | 4.22 / 1.81 ms | 4.97 / 2.98 ms |
| **S2b** `pc3d_tier3` / `pc3d_dt3` / `stgcn` FP16 | (`Validate` F1 1.0000 on Champion 2) | 1.43 / 1.44 / 6.17 (Orin) | — | **0.81/0.80/1.40** Norm; **0.70/0.69/0.84** Graph |

*Note:* Stage 2a TRT `float16` `x.dot(x)` overflow in `normalize_skeleton_clip` was fixed by casting keypoints to `np.float32`, and `stgcn` was exported as static `M=1` via `onnxsim` (`0.000e+00` diff) for Jetson TRT 8.5.2 compatibility.

---

## 5. Stage 2 Breakthrough: Real Lab Normals & Frame-Exact Relabeling (Nov 13 to Dec 4)

### 5.1 Proving Real Lab Normals Were the Missing Piece (Nov 13–15)
- **OpenSim 3D multi-direction re-filming (`OPENSIM_REFILM`):** Verified the 3-model training code is bug-free (self-test F1 `0.987–1.000`) and original attack motions transfer to Nov 5 (`92.8%` seen as attack, `74.4%` right class), but 8-yaw re-filming worsened Take 002 attack-vs-normal AUC (`0.413 -> 0.363 -> 0.330`).
- **Nov 14 recording & automatic clip cutting (`STAGE2_SAMPLES`, `LAB_SEGMENTS`):** Extended the recording plan from 84 to **179 takes** (with `1920x1440` crop fixing earlier `2560x1440` frame drops), capturing real `train_normal` repeats, held-out `test_*` (`025–036`), and object confusers (`048–057`). Cutting with `cut_segments.py` (`504` Nov 5 + `511` Nov 14 clips; Oct 31 clip 043 kick excluded) and retraining (`RELABEL_ALL_DATA` §7) jumped unseen `test14` AUC from `0.611` (`nov5`) -> `0.761` (`clips`) -> **`0.813`** (`all`, `40/60` strikes) and Take 002 to `0.905`. However, coarse 1.7 s speed cuts + `GUARD=30` + unlabelled stretches/strikes capped low-FA recall at `8–9/60` (`<=2` FA).

### 5.2 Frame-Exact Relabeling & `relabel_v1` Promotion (Dec 4)
Relabeled all **358 real items** (`271` short clips + `87` lab takes; simulated datasets skipped) via 100% AI eye inspection + Pass-2 model cross-check across `14,712` windows (`594` flags audited with RGB + 17-joint skeleton overlay + normalized wrist speeds -> `21` additions, `63` boundary adjustments, `135` removals; `unsure` `142 -> 6`). Using the exact `[clear_start, violent_end]` 50-frame overlap rule (no `GUARD`; `is_violent=1` includes `knife_attack`, `object_strike`, and `violent_lookalike` wide stretches/swings per owner policy) yielded **853 violent events + 76 normal-only items** (`data/stage2_relabel/intervals.csv`). Retraining the 3-model recipe strictly on `split == "train"` (`14,559` windows) produced **`relabel_v1`** (seed-1 `output_blend`, calibrated at `normal_q99 = 2.3663`, TensorRT FP16 max \|PT − TRT\| `<= 0.000691`, `3.83–3.84 ms`/clip vs `10.85–10.93 ms` PyTorch on RTX 3090):

| Model | Split | Window AUC | `normal_q99` P / R / F1 | `normal_q99` Ev Caught / FA | `best_f1_cal` P / R / F1 (preFP / postFP) |
|---|---|---|---|---|---|
| `live_cascade_shipped` | `test14` | 0.493 | 0.185 / 0.006 / 0.011 | 4/142, 11 FA | — |
| `sim3` *(shipped)* | `test14` | 0.713 | 0.761 / 0.063 / 0.117 | 35/142, 7 FA | 0.617 / 0.685 / 0.649 (0.604 / 0.381) |
| `exp_segments_clips` | `test14` | 0.908 | 0.944 / 0.276 / 0.427 | 87/142, 6 FA | 0.806 / 0.804 / 0.805 (0.250 / 0.164) |
| `exp_segments_all` | `test14` | 0.855 | 0.883 / 0.488 / 0.629 | 111/142, 13 FA | 0.702 / 0.817 / 0.755 (0.667 / 0.358) |
| **`relabel_v1` 3-seed** | **`test14`** | **0.943** | **0.918 / 0.697 / 0.792** | **128.0/142, 7.7 FA** | **0.832 / 0.878 / 0.854 (0.146 / 0.157)** |
| **`relabel_v1` TRT FP16 (s1)** | **`test14`** | **0.9447** | **0.9184 / 0.7248 / 0.8102** | **128/142, 9 FA** | — |
| `sim3` *(shipped)* | `test31` | 0.747 | 1.000 / 0.007 / 0.014 | 2/41, 0 FA | 0.778 / 0.569 / 0.657 (0.500 / 0.200) |
| **`relabel_v1` 3-seed** | **`test31`** | **0.963** | **0.956 / 0.616 / 0.749** | **39.0/41, 4.0 FA** | **0.914 / 0.828 / 0.869 (0.125 / 0.044)** |
| **`relabel_v1` TRT FP16 (s1)** | **`test31`** | **0.9641** | **0.9444 / 0.6448 / 0.7664** | **40/41, 5 FA** | — |
| `sim3` *(shipped)* | `test_confuser` | 0.854 | 0.242 / 0.020 / 0.037 | 6/54, 9 FA | 0.674 / 0.802 / 0.733 (0.545 / 0.552) |
| **`relabel_v1` 3-seed** | **`test_confuser`** | **0.983** | **0.943 / 0.799 / 0.865** | **51.0/54, 6.3 FA** | **0.877 / 0.928 / 0.902 (0.636 / 0.241)** |
| **`relabel_v1` TRT FP16 (s1)** | **`test_confuser`** | **0.9782** | **0.9222 / 0.8101 / 0.8625** | **51/54, 6 FA** | — |

---

## 6. Full Raw-Video End-to-End Benchmark & Per-Track Weapon Gate Upgrade (Dec 4)

`scripts/bench_full_pipeline_e2e.py` replayed `ProductionHierarchicalPipeline` (all TensorRT FP16 `384x640`, deterministic 30 FPS virtual clock) on 24 held-out raw `.avi` takes: `test14` (12 takes, 14.40 min, 142 events), `test31` (`002_checkerboard`, 3.62 min, 42 events), `test_confuser` (`048–057`, 10 takes, 6.99 min, 0 knife threats), plus `042_put_down_table` (gate stress test, 1.89 min).

Upgrading `WeaponMotionGate` from flat 2-hit arming (`v1`) to **per-track 3-hit arming (`v2`: `max_move=6.0`, `arm_hits=3`, per-object `static_run`)** eliminated all 3 `test_confuser` false-alarm episodes (caused by two Stage 1 flickers on `052_wallet_strike` and `054_pen_strike`) with zero loss in real knife event catch:

| Split | Gate Version | S1 Dets | Discarded Before 2a | Armed Ep | Clips -> 2a | Hand Gate Drops | Ev Caught (`Δ=30` / 1.0 s) | FD Clips / Ep (`FA/min`) |
|---|---|---|---|---|---|---|---|---|
| `test14` (all) | Flat 2-hit (`v1`) | 988 | 45 | 21 | 1,533 | 0 | 140/142 (98.6%) | 37 / 9 (0.96) |
| `test14` (all) | **Track 3-hit (`v2`)** | 988 | **60** | 20 | 1,498 | **0** | **140/142 (98.6%)** | 36 / 10 (**1.07**) |
| `test31` | Flat 2-hit (`v1`) | 476 | 14 | 1 | 648 | 0 | 40/42 (95.2%) | 12 / 3 (1.56) |
| `test31` | **Track 3-hit (`v2`)** | 476 | 12 | 1 | 648 | **0** | **40/42 (95.2%)** | 12 / 3 (**1.56**) |
| `test_confuser` | Flat 2-hit (`v1`) | 22 | 16 (72.7%) | 4 | 45 | 0 | — | 27 / 3 (0.43, 8/10 clean) |
| `test_confuser` | **Track 3-hit (`v2`)** | 22 | **22 (100%)** | **0** | **0** | — | — | **0 / 0 (0.00, 10/10 clean)** |
| `042_put_down_table` *(sep.)* | **Track 3-hit (`v2`)** | 114 | **34** (vs 19 `v1`) | **9** | **197** | **10** (`5 far / 5 no_person`) | — | **0 / 0 (0.00)** |

- **Failure attribution (`Δ=30`):** **Zero** events missed by Stage 1, static gate, or hand gate (`100%` of 184 events reached Stage 2b; only 4 scored below `normal_q99`). Tolerance sensitivity (`v1`): `Δ=15` (0.5 s) -> `139/142 (97.9%)` / `40/42 (95.2%)`; `Δ=0` -> `133/142 (93.7%)` / `40/42 (95.2%)`.
- **RTX 3090 E2E TensorRT median / p95 latencies:** Stage 1 `8.38–14.51 / 11.34–19.59 ms/scan`, Stage 2a `8.48–10.10 / 12.91–16.59 ms/frame`, Stage 2b `10.90–13.83 / 15.42–21.79 ms/clip`.

---

## 7. Conclusions, Open Limitations & Recommended Next Steps

**Conclusions**
1. **Stage 1 works on the live camera:** Cleaning `lab_gt_clean`, fixing the Ultralytics `8.4.6` optimizer bug and the KD `one2one` NMS bug, and distilling `YOLO26x -> YOLO26n` produced a fast, accurate detector (`74.91%` GT F1, `40.84%` Lab Mean, `1.32 ms` Graph on RTX 3050, `2.21 ms` Graph on AGX Orin).
2. **Real lab normals + frame-exact relabeling solved Stage 2:** Moving from coarse speed cuts and synthetic-only normals (`sim3`) to frame-exact relabeled real data (`relabel_v1`) lifted `test14` / `test31` Window AUC to `0.945` / `0.964` and E2E event catch to **98.6% (`140/142`)** and **95.2% (`40/42`)**.
3. **Per-track 3-hit weapon gating eliminates non-knife confusers:** `test_confuser` (wallet, pen, phone, remote strikes) dropped from `3` false-alarm episodes to **`0/10` takes** (`22/22` Stage 1 hits blocked before Stage 2a).
4. **Architectural compression beat quantization/pruning at `B=1`:** Distilling down to `YOLO26n` in FP16 outperformed both INT8 Q/DQ (which added Reformat overhead) and channel pruning on real RTX 3050 and Jetson AGX Orin hardware.

**Open Limitations & What Was Not Checked**
1. **Single actor, single room, same-day split:** Nov 14 training and test takes share the same room and actor; cross-person and cross-room generalization is untested.
2. **Knife-in-hand normal false alarms (`1.07–1.56 FA/min`):** When a knife is visible and moving in hand during non-attack motions, Stage 2b still emits ~1–1.5 false-alarm episodes per minute.
3. **Production CUDA Graphs & live E2E hardware timing:** Production `src/` still calls Ultralytics `AutoBackend` without CUDA Graphs; live multi-threaded wall-clock E2E and Edge PC (RTX 3050) / Jetson AGX Orin E2E latencies were not measured, and **Jetson Orin Nano (`sm_87`, 32 TCs)** was never physically timed (only `B=10` proxy + AGX Orin `MODE_50W` TRT `8.5.2.2`, whose Jetson-built engine accuracy was not re-evaluated).
4. **Remaining audit & stability gaps:** `3,589` Safe S1 train frames and `522` Pass-1 agreed S2 events were not re-inspected; `Stage 1 26n_kd26x` trails `26s` slightly on small-knife GT recall (`84.58%` vs `89.58%`) and `26n-pose_kd26x` had 2 ByteTrack ID switches on Take 002; one unresolved `0xC0000409` fail-fast crash occurred in an earlier `sim3` run.

**Recommended Next Steps:** Wire CUDA Graphs into `src/` for Stage 1 and Stage 2a; record multi-person, multi-room test takes for a clean generalization benchmark; run live E2E timing on the Edge PC (RTX 3050) and Jetson Orin; and add temporal/hysteresis filtering or harder normal-with-knife training examples to push `1.07–1.56 FA/min` lower.

---

## 8. Datasets (Disk-Verified Inventory, 2026-12-04)

Root: `d:\Intern AI Project\hierarchical-threat-detection-edge-ai\data\`

| Path | Contents | Used for |
|---|---|---|
| `Ground_Truth_Dataset/` | 715 images (`With_Coat`, `Without_Coat`, `OOD`), 240 original auto-labels | Legacy Stage 1 comparison benchmark |
| `Ground_Truth_Dataset_v2/` | 625 `.jpg` images, 506 `.txt` label files (342 boxes) | Cleaned Stage 1 external test set |
| `stage1_negatives/lab_gt_clean/` | **4,395** train images (`train.txt`), **350** val images (`val.txt`), 3 classes | Stage 1 clean training set |
| `lab_stage1_gt/` | **3,291** train (`train.txt`), **2,842** test (`test.txt`); 1,437 visibility-split test knives | Stage 1 lab ground truth & visibility targets |
| `Cut-Down/`, `Stab/`, `Thrust/` | 47 / 28 / 43 = 118 videos + pose XMLs | Original Stage 2 training (`train` in `relabel_v1`) |
| `Validate/` | `With_Coat`, `Without_Coat`, `OOD` (298 files total; 104 attack + 44 OOD matched XMLs) | Stage 2 validation (`train` in `relabel_v1`) |
| `False Detected Clip/` | 5 videos + 5 skeleton XMLs | Earlier false-alarm cases |
| `Simulated/`, `Simulated_v2/`, `exp_A_old/`, `exp_H_all/` | 9,900 / 13,200 / 12,017 / 12,017 files | Simulator experiments (`sim`, `sim3`; skipped in `relabel_v1`) |
| `lab_recordings/2026-10-31/` | Takes 001 & 002 (`002_checkerboard`: 3.62 min, 42 relabeled events) | Stage 2 `test31` held-out test |
| `lab_recordings/2026-11-05/` | 30 `.avi` in `train_attack/` + `calib/` + `segments/` (504 clips) | Stage 2 `train` & `cal` |
| `lab_recordings/2026-11-14/` | 57 raw `.avi` (`6 train_attack`, `29 train_normal`, `11 test_attack`, `1 test_normal`, `10 confuser`) + `segments/` (511 clips) | Stage 2 `train`, `cal`, `test14`, `test_confuser` |
| `stage2_relabel/intervals.csv` | 930 lines: **853** violent events (`692` knife, `89` object, `72` lookalike) + **76** normal-only | Frame-exact Stage 2 ground truth (`relabel_v1`) |

---

## 9. Complete Reference Index (All 28 Reports in `reports/` + Archive)

All paths below are under `reports/` unless noted.

| Date (2026) | File | What it covers | Used in |
|---|---|---|---|
| Jan–Sep | `PROJECT_SUMMARY_FOR_ADVISOR.md` §9 (Archive) | Jan–Sep Stage 1 distillation, P2 attempts, Stage 2 v1.00–v5.10, TensorRT v6.00 | 2 |
| Oct 8 | `MODIFICATION_REPORT_CAMERA_HOTSWAP_PYTORCH.md` | Camera discovery, hot-swap, `.bat` fixes | 2 |
| Oct 22 | `opencv_ui_bottleneck_and_refactoring_report.md` | 15 -> 30 FPS display fix (`timeBeginPeriod`, ROI blend) | 2 |
| Oct 22 | `MODIFICATION_REPORT_STAGE2_DEBUG_TRACER.md` | Debug tracer & double-normalization bug | 2 |
| Oct 31, Dec 4 | `MODIFICATION_REPORT_WEAPON_GATES.md` | Static filter, hand gate, & Dec 4 per-track 3-hit upgrade | 2, 6 |
| Nov 5 | `MODIFICATION_REPORT_STAGE2_CATCHUP.md` | Catch-up mode & ByteTrack fix (`34.0 -> 11.5 ms`) | 2 |
| Nov 5 | `MODIFICATION_REPORT_SKELETON_SIMULATOR.md` | Skeleton simulator & 0/23 live diagnosis | 2 |
| Nov 5 | `MODIFICATION_REPORT_STAGE2_RETRAIN_SIM.md` | `sim` (sim v2) retraining & shortcut analysis | 2 |
| Nov 5 | `MODIFICATION_REPORT_STAGE2_SIM3.md` | Corrected simulator `sim3` & TRT silent-error fix | 2 |
| Nov 5 | `NEXT_CONVERSATION_PROMPT.md` | Nov 5 handoff snapshot | — |
| Nov 7 | `MODIFICATION_REPORT_STAGE2_EDITOR.md` | Motion editor & OpenSim body filter | 2 |
| Nov 12 | `MODIFICATION_REPORT_STAGE2_POC_FINDINGS.md` | Why 1.000 F1 was an artifact & `rmd_reference` bug | 2 |
| Nov 13 | `PROJECT_SUMMARY_FOR_ADVISOR.md` | Nov 13 milestone summary (52 archive reports + Oct–Nov 12) | 1, 2 |
| Nov 13 | `MODIFICATION_REPORT_STAGE2_OPENSIM_REFILM.md` | 8-yaw OpenSim re-filming of original dataset | 5.1 |
| Nov 13 | `MODIFICATION_REPORT_STAGE1_PHONE_NEGATIVES.md` | Phone false alarms & negative-only recall collapse | 3.1 |
| Nov 13–14 | `Edge Knife Detection Literature Review.md` | BCE/STAL diagnosis, `phone` class, WeDePE, CrossKD | 3.1 |
| Nov 14 | `MODIFICATION_REPORT_STAGE2_SAMPLES.md` | 179-take plan, `1920x1440` crop fix, `0xC0000409` crash | 2, 5.1 |
| Nov 14 | `MODIFICATION_REPORT_LAB_SEGMENTS.md` | Automatic clip cutting across Oct 31, Nov 5, Nov 14 | 5.1 |
| Nov 15 | `MODIFICATION_REPORT_STAGE2_RELABEL_ALL_DATA.md` | Relabelled 3-day clips & first unseen `test14` benchmark | 5.1 |
| Nov 17–18 | `MODIFICATION_REPORT_STAGE1_CONF_RULES.md` | 7,338-rule confidence, gate & bridge sweep | 3.3 |
| Nov 13–19 | `MODIFICATION_REPORT_STAGE1_MODEL_COMPARISON.md` | Phone class, `0.25x` scale artifact, `8.4.6` bug, `GTv2`, `lab_stage1_gt` | 3.1–3.3 |
| Nov 19–21 | `MODIFICATION_REPORT_STAGE1_MISSES.md` | Miss breakdown, blur/dark aug, KD `one2one` NMS bug, seed noise | 3.3 |
| Nov 21 | `MODIFICATION_REPORT_STAGE1_LABEL_RECHECK.md` | 878-candidate eye recheck & +113 (-34 dup) lab test boxes | 3.3 |
| Nov 21 | `MODIFICATION_REPORT_STAGE1_TARGETS.md` | Visibility split (925 clear) & both Stage 1 targets met | 3.3 |
| Nov 25–26 | `MODIFICATION_REPORT_STAGE1_TRAIN_AUDIT.md` | OOF/TracIn/k-NN `/swarm` audit, `lab_gt_clean`, `kdgtclean` | 3.4 |
| Nov 27–30 | `Ampere Edge YOLO Compression Methods.md` | Ampere INT8 QAD, DepGraph pruning & `YOLO26n` strategy | 4 |
| Nov 28–Dec 1 | `MODIFICATION_REPORT_AMP_EDGE_SPEED.md` | 12-phase compression + RTX 3050 (31) & AGX Orin (34) benchmarks | 4 |
| Dec 4 | `MODIFICATION_REPORT_STAGE2_FRAME_RELABEL.md` | Frame-exact relabeling (358 items) & **`relabel_v1`** promotion | 5.2 |
| Dec 4 | `MODIFICATION_REPORT_E2E_PIPELINE_BENCHMARK.md` | Full 24-take raw-video TensorRT E2E benchmark (`v1` & `v2` gate) | 6 |
