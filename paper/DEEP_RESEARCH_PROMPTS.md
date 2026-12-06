# Gemini Deep Research Prompt Pack for Paper Literature Review & BibTeX Verification

Use the prompts below in **Gemini Deep Research** to fill the `% TODO_DEEP_RESEARCH` markers in [`main.tex`](main.tex) and verify every entry in [`references.bib`](references.bib) before uploading to arXiv or submitting to an IEEE venue.

> **Why split into 2 prompts instead of 1?**
> Your existing reports (`reports/Edge Knife Detection Literature Review.md` and `reports/Ampere Edge YOLO Compression Methods.md`) already covered most Stage 1 knife detection and Ampere quantization literature. What is **missing** for a strong arXiv/IEEE Related Work section is:
> 1. **Prompt 1 (Main Gap):** Skeleton-based violence/assault detection, two-stage weapon+action cascades, temporal action boundary relabeling, and small-batch TensorRT CUDA Graph / Q-DQ edge benchmarks (2022–2026).
> 2. **Prompt 2 (Verification):** Exact BibTeX metadata verification (authors, title, venue, volume/pages/DOI/arXiv ID) for all references cited in `references.bib` and your earlier literature reviews.

---

## Prompt 1 — Related Work Gaps (Copy & Paste into Gemini Deep Research)

```text
I am writing an arXiv / IEEE applied computer vision & edge systems paper on a real-time, three-stage hierarchical pipeline for bladed-weapon assault detection on NVIDIA Ampere edge GPUs (RTX 3050 and Jetson AGX Orin):
- Stage 1: 3 FPS YOLO26x-distilled YOLO26n FP16 weapon detector (384x640, explicit "phone" confuser class) + per-track 3-hit motion gate + wrist-to-box torso-normalized hand proximity gate.
- Stage 2a: 30 FPS YOLO26n-pose + ByteTrack actor locking over a hybrid TurboJPEG ring buffer.
- Stage 2b: 3-model skeleton action ensemble (two 598k-param PoseConv3D models + ST-GCN) trained on frame-exact relabeled real CCTV intervals with boundary-aware hard-negative sampling and calibrated at normal_q99.
- Compression study: 34 TensorRT engines proving that at batch=1 on Ampere edge GPUs, dense FP16 super-teacher distillation + CUDA Graphs outperforms mixed-precision INT8 Q/DQ (due to Reformat overhead) and channel pruning.

Please perform a rigorous literature review (prioritizing peer-reviewed IEEE/CVPR/ICCV/ECCV/AAAI/NeurIPS/ACM/MDPI/Neurocomputing/KBS papers from 2021–2026, plus reputable arXiv preprints) covering ONLY these 4 specific areas. For every paper you cite, provide: (a) exact authors, full title, venue, year, DOI or arXiv ID, (b) 1–2 sentences on method & headline numbers, and (c) how it differs from our system. Do NOT invent or guess any citation details—omit any paper whose metadata you cannot directly verify.

Area 1 — Skeleton-Based Violence / Weapon-Assault Action Recognition & Multi-Stage Cascades (2021–2026):
- Find 5–8 peer-reviewed papers that use 2D/3D pose estimation + ST-GCN / PoseConv3D / CTR-GCN / skeleton transformers specifically for CCTV violence, fighting, or knife/armed assault detection (especially two-stage or weapon+pose cascaded surveillance systems).
- Highlight whether they evaluate on trimmed benchmark clips (e.g., RWF-2000, Hockey Fight, RLVS, UBI-Fights) vs. continuous raw multi-minute CCTV with false-alarms-per-minute (FA/min) and non-weapon handheld confusers.

Area 2 — Small-Batch (B=1) Edge TensorRT Compression, Q/DQ Reformat Overhead & CUDA Graphs (2022–2026):
- Find 4–6 peer-reviewed papers or official NVIDIA technical reports documenting:
  (i) INT8 Q/DQ quantization running slower than FP16 at batch=1 on compact CNN/YOLO edge models due to Q/DQ Reformat nodes or kernel-launch overhead on Jetson Orin / Ampere GPUs,
  (ii) CUDA Graph replay removing host CPU enqueue overhead on Jetson / Windows WDDM for real-time vision pipelines,
  (iii) super-teacher knowledge distillation into compact FP16 edge detectors/pose models outperforming pruning or INT8 PTQ/QAT.

Area 3 — Data-Centric Label Auditing & Temporal Boundary Noise in Video Action / Surveillance Detection (2021–2026):
- Find 4–5 peer-reviewed papers on:
  (i) label-error detection in object detection (e.g., Confident Learning / out-of-fold loss / TracIn / feature-outlier triage for bounding boxes),
  (ii) temporal boundary annotation noise / frame-exact relabeling / boundary-aware hard-negative sampling in untrimmed temporal action detection or video anomaly detection.

Area 4 — Recent Weapon/Knife CCTV Surveillance Benchmarks & Explicit Confuser Classes (2022–2026):
- Find 3–5 verified peer-reviewed papers covering:
  (i) the Armed CCTV Footage (ACF) dataset (MDPI Sensors 2022),
  (ii) recent 2024–2026 YOLO-based knife/weapon surveillance benchmarks with handheld confusers (phones, wallets, pens) and false-alarm-rate (FA/min or FAPH) evaluation,
  (iii) temporal filtering / tracking-based weapon false-positive suppression in live CCTV.

Output format:
1. Four short, publication-ready prose paragraphs (one per Area) written in crisp IEEE tone (no buzzwords) showing how each paper contrasts with our pipeline.
2. A clean, verified BibTeX block containing ONLY papers whose exact title, authors, venue, year, and DOI/arXiv ID you directly confirmed from primary sources.
```

---

## Prompt 2 — Verify Existing `references.bib` & Earlier Lit-Review Citations (Optional Quick Check)

```text
Please verify the exact primary-source bibliographic metadata (exact author names, full paper title, venue/journal, volume, issue, pages, year, DOI or arXiv ID) and output clean, error-free BibTeX entries for the following specific works referenced in our project notes:

1. Ultralytics YOLO26 technical report / official citation (verify if arXiv:2509.25164 or arXiv:2606.03748 or official Ultralytics docs is the primary reference, and check its exact authors and title).
2. QATDet / Object-Scale-Aware (OSA) feature distillation (cited in our notes as ISPRS Congress 2026, bgd.ed.tum.de/pdf/2026_full_ISPRSCongress_QATDet.pdf) — confirm exact authors, title, venue, and year.
3. NVIDIA Quantization-Aware Distillation (QAD) technical report (arXiv:2601.20088 or NVIDIA Nemotron QAD report) — confirm exact authors, title, year.
4. "Comparative analysis of previous YOLO detectors and YOLOv26s for real-time weapon detection in video surveillance" (Frontiers in Computer Science, 2026, DOI 10.3389/fcomp.2026.1789702) — confirm exact authors, title, and year.
5. "ACF: An Armed CCTV Footage Dataset for Enhancing Weapon Detection" (MDPI Sensors 2022, Vol. 22, No. 19, 7158) — confirm exact authors, title, volume, pages.
6. "AI-Based Weapon Detection for Security Surveillance" PRISMA review (MDPI Electronics 2025, 14(23), 4609) — confirm exact authors and title.
7. "Distributed Intelligent Video Surveillance for Early Armed Robbery Detection" (arXiv:2410.09731) — confirm exact authors, title, and year.
8. Confirm exact page numbers and venues for:
   - Do & Kim, "SkateFormer: Skeletal-Temporal Transformer for Human Action Recognition" (ECCV 2024)
   - Fang et al., "Isomorphic Pruning for Vision Models" (ECCV 2024)
   - Ren et al., "A Simple Fix to Mahalanobis Distance for Improving Near-OOD Detection" (arXiv:2106.09022)
   - Lamas et al., "Human Pose Estimation for Mitigating False Negatives in Weapon Detection in Video-Surveillance" (Neurocomputing 2022)

Flag any item whose metadata cannot be confirmed from a primary source so I can exclude it.
```
