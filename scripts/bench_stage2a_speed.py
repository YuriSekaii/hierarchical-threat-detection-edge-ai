"""
scripts/bench_stage2a_speed.py

Comprehensive Stage 2a Speed & Downstream Stage 2b Quality Benchmark:
Evaluates all 5 Stage 2a 384x640 TensorRT engines:
  1. yolo26s-pose (FP16 baseline, preserved)
  2. yolo26n-pose (FP16 Nano)
  3. yolo26s-pose_pruned30 (FP16 Pruned -25.7% MACs + Pose KD)
  4. yolo26s-pose_int8ptq (Mixed-Precision INT8 PTQ)
  5. yolo26s-pose_int8qad (Mixed-Precision INT8 QAD + Pose KD)

Measures:
  - Complexity (MACs, Params) & TensorRT engine profile (size, layers, precisions, Reformats)
  - RTX 3090 B=1 pure GPU + E2E 1920x1440 latency, plus B=10 Ampere compute-saturation proxy
  - Lab Take 002 (300 & 150 frames) ByteTrack + raw pixel & torso-normalized keypoint parity
  - Downstream Stage 2b 3-model cascade (Stage2bStaircaseEngine: pc3d_tier3 -> pc3d_dt3 -> stgcn)
    on data/Validate (all >=50f mp4s + 77-video compare_champions_live subset) and
    data/lab_recordings/2026-10-31/segments/*.avi (59 clips)
"""

import argparse
import glob
import json
import os
import sys

import cv2
import modelopt.onnx.autocast as moa
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.nn import TensorQuantizer
import numpy as np
import onnx
import torch
import torch_pruning as tp
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from ultralytics import YOLO

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from scripts.bench_ampere_orin_proxy import bench_engine as bench_trt_b_engine
from scripts.bench_step2_int8 import bench_gpu_latency
from scripts.quantize_stage1_ptq import (
    build_entropy_int8_config,
    inspect_engine_layers,
    lock_sensitive_layers_fp16,
    patch_residual_add_quantizers,
)
from scripts.record_takes import crop_4_3
from src.dataset import ActionDataset, resolve_data_paths
from src.engine_builder import build_engine_from_onnx
from src.skeleton_utils import normalize_skeleton_clip
from src.stage2a_pose_tracker import Stage2aPoseTracker, compute_iou
from src.stage2b_staircase import Stage2bStaircaseEngine

PROXY_DIR = os.path.join(REPO_DIR, "results", "amp_edge_speed", "proxy_b10_stage2a")
OUT_JSON = os.path.join(REPO_DIR, "results", "amp_edge_speed", "stage2a_speed_bench.json")

MODELS = [
    {
        "label": "yolo26s-pose",
        "engine": "weights/yolo26s-pose.engine",
        "pt": "weights/yolo26s-pose.pt",
        "calib": None,
    },
    {
        "label": "yolo26n-pose",
        "engine": "weights/yolo26n-pose.engine",
        "pt": "weights/yolo26n-pose.pt",
        "calib": None,
    },
    {
        "label": "yolo26s-pose_pruned30",
        "engine": "weights/yolo26s-pose_pruned30.engine",
        "pt": "weights/yolo26s-pose_pruned30_best.pt",
        "calib": None,
    },
    {
        "label": "yolo26s-pose_int8ptq",
        "engine": "weights/yolo26s-pose_int8ptq.engine",
        "pt": "weights/yolo26s-pose.pt",
        "calib": "weights/yolo26s-pose_int8ptq_calib.pt",
    },
    {
        "label": "yolo26s-pose_int8qad",
        "engine": "weights/yolo26s-pose_int8qad.engine",
        "pt": "weights/yolo26s-pose.pt",
        "calib": "weights/yolo26s-pose_int8qad_best.pt",
    },
    {
        "label": "yolo26n-pose_kd_fp16",
        "engine": "weights/yolo26n-pose_kd_fp16.engine",
        "pt": "weights/yolo26n-pose_kd_fp16_best.pt",
        "calib": None,
    },
    {
        "label": "yolo26n-pose_kd26x_fp16",
        "engine": "weights/yolo26n-pose_kd26x_fp16.engine",
        "pt": "weights/yolo26n-pose_kd26x_fp16_best.pt",
        "calib": None,
    },
    {
        "label": "yolo26n-pose_int8ptq",
        "engine": "weights/yolo26n-pose_int8ptq.engine",
        "pt": "weights/yolo26n-pose.pt",
        "calib": "weights/yolo26n-pose_int8ptq_calib.pt",
    },
    {
        "label": "yolo26n-pose_int8qad",
        "engine": "weights/yolo26n-pose_int8qad.engine",
        "pt": "weights/yolo26n-pose.pt",
        "calib": "weights/yolo26n-pose_int8qad_best.pt",
    },
    {
        "label": "yolo26n-pose_kd26x_int8ptq",
        "engine": "weights/yolo26n-pose_kd26x_int8ptq.engine",
        "pt": "weights/yolo26n-pose_kd26x_fp16_best.pt",
        "calib": "weights/yolo26n-pose_kd26x_int8ptq_calib.pt",
    },
    {
        "label": "yolo26n-pose_kd26x_int8qad",
        "engine": "weights/yolo26n-pose_kd26x_int8qad.engine",
        "pt": "weights/yolo26n-pose_kd26x_fp16_best.pt",
        "calib": "weights/yolo26n-pose_kd26x_int8qad_best.pt",
    },
    {
        "label": "yolo26n-pose_pruned25_fp16",
        "engine": "weights/yolo26n-pose_pruned25_fp16.engine",
        "pt": "weights/yolo26n-pose_pruned25_fp16_best.pt",
        "calib": None,
    },
    {
        "label": "yolo26n-pose_pruned25_int8ptq",
        "engine": "weights/yolo26n-pose_pruned25_int8ptq.engine",
        "pt": "weights/yolo26n-pose_pruned25_fp16_best.pt",
        "calib": "weights/yolo26n-pose_pruned25_int8ptq_calib.pt",
    },
    {
        "label": "yolo26n-pose_pruned25_int8qad",
        "engine": "weights/yolo26n-pose_pruned25_int8qad.engine",
        "pt": "weights/yolo26n-pose_pruned25_fp16_best.pt",
        "calib": "weights/yolo26n-pose_pruned25_int8qad_best.pt",
    },
    {
        "label": "yolo26n-pose_pruned25_kd26x_fp16",
        "engine": "weights/yolo26n-pose_pruned25_kd26x_fp16.engine",
        "pt": "weights/yolo26n-pose_pruned25_kd26x_fp16_best.pt",
        "calib": None,
    },
    {
        "label": "yolo26n-pose_kd26x_pruned25_fp16",
        "engine": "weights/yolo26n-pose_kd26x_pruned25_fp16.engine",
        "pt": "weights/yolo26n-pose_kd26x_pruned25_fp16_best.pt",
        "calib": None,
    },
]


def count_model_complexity(pt_rel: str) -> dict:
    pt_path = os.path.join(REPO_DIR, pt_rel)
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt and "train_args" not in ckpt:
        m = ckpt["model"].cpu().float().eval()
    else:
        m = YOLO(pt_path, task="pose").model.cpu().float().eval()
    x = torch.randn(1, 3, 384, 640)
    macs, params = tp.utils.count_ops_and_params(m, x)
    return {"macs_g": round(macs / 1e9, 3), "params_m": round(params / 1e6, 3)}


def ensure_pose_b10_engine(spec: dict) -> str:
    os.makedirs(PROXY_DIR, exist_ok=True)
    label = spec["label"]
    b10_engine = os.path.join(PROXY_DIR, f"{label}_b10.engine")
    if os.path.exists(b10_engine):
        return b10_engine

    pt_path = os.path.join(REPO_DIR, spec["pt"])
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt and "train_args" not in ckpt:
        nn_model = ckpt["model"].cpu().float().eval()
    else:
        nn_model = YOLO(pt_path, task="pose").model.cpu().float().eval()

    nn_model.fuse()
    nn_model.end2end = True
    head = nn_model.model[-1]
    head.export = True
    head.format = "onnx"
    head.end2end = True
    head.max_det = 300
    head.shape = None

    if spec["calib"] is not None:
        calib_path = os.path.join(REPO_DIR, spec["calib"])
        mtq.quantize(nn_model, build_entropy_int8_config(), forward_loop=None)
        patch_residual_add_quantizers(nn_model)
        sd = torch.load(calib_path, map_location="cpu", weights_only=False)
        for name, mod in nn_model.named_modules():
            if isinstance(mod, TensorQuantizer):
                k = f"{name}._amax"
                if k in sd:
                    mod.amax = sd[k].clone().detach().cpu()
                    mod.enable_quant()
                    mod.disable_calib()
        nn_model.load_state_dict(sd, strict=False)
        lock_sensitive_layers_fp16(nn_model, lock_p3=False)

    nn_model.cpu().eval()
    fp32_onnx = os.path.join(PROXY_DIR, f"{label}_b10_fp32.onnx")
    fp16_onnx = os.path.join(PROXY_DIR, f"{label}_b10_fp16.onnx")
    dummy = torch.zeros(10, 3, 384, 640, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            nn_model, dummy, fp32_onnx, opset_version=17,
            input_names=["images"], output_names=["output0"],
            do_constant_folding=True,
        )
    mp = moa.convert_to_mixed_precision(
        onnx_path=fp32_onnx, low_precision_type="fp16",
        data_max=2048, keep_io_types=False, providers=["cpu"],
    )
    onnx.save(mp, fp16_onnx)

    meta = {
        "description": f"Stage 2a B=10 Proxy ({label})",
        "author": "Ultralytics",
        "version": "8.4.9",
        "stride": 32,
        "task": "pose",
        "batch": 10,
        "imgsz": [384, 640],
        "names": {0: "person"},
        "kpt_shape": [17, 3],
        "end2end": True,
    }
    build_engine_from_onnx(onnx_path=fp16_onnx, engine_path=b10_engine, metadata=meta, workspace_gb=2.0)
    return b10_engine


def _extract_video_kpts(tracker: Stage2aPoseTracker, video_path: str, use_crop_4_3: bool = False, max_frames: int = 0):
    cap = cv2.VideoCapture(video_path)
    pred = getattr(tracker.pose_model, "predictor", None)
    if pred is not None and hasattr(pred, "trackers"):
        for trk in pred.trackers:
            trk.reset()
    tracker.reset_tracking()
    kpts_list, boxes_list, tids_list = [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if use_crop_4_3:
            frame = crop_4_3(frame)
        kp, bx, tid = tracker.extract_actor_pose(frame)
        kpts_list.append(kp)
        boxes_list.append(bx)
        tids_list.append(tid)
        if max_frames > 0 and len(kpts_list) >= max_frames:
            break
    cap.release()
    return np.stack(kpts_list) if kpts_list else np.zeros((0, 17, 2), dtype=np.float32), boxes_list, tids_list


def compute_take002_parity(base_out: dict, cand_out: dict, n_frames: int) -> dict:
    ious, px_drifts, norm_drifts = [], [], []
    base_k = base_out["kpts"][:n_frames]
    cand_k = cand_out["kpts"][:n_frames]
    for i in range(n_frames):
        bf, bc = base_out["boxes"][i], cand_out["boxes"][i]
        if bf is not None and bc is not None:
            ious.append(compute_iou(bf, bc))
        kf, kc = base_k[i], cand_k[i]
        valid = (np.any(kf != 0, axis=-1)) & (np.any(kc != 0, axis=-1))
        if np.any(valid):
            px_drifts.extend(np.linalg.norm(kf[valid] - kc[valid], axis=-1).tolist())

    # Torso-normalized L2 drift (matching Stage 2b input space)
    base_norm = normalize_skeleton_clip(base_k.copy())
    cand_norm = normalize_skeleton_clip(cand_k.copy())
    for i in range(n_frames):
        valid = (np.any(base_k[i] != 0, axis=-1)) & (np.any(cand_k[i] != 0, axis=-1))
        if np.any(valid):
            norm_drifts.extend(np.linalg.norm(base_norm[i][valid] - cand_norm[i][valid], axis=-1).tolist())

    tids = [t for t in cand_out["tids"][:n_frames] if t is not None]
    uniq_ids = len(set(tids))
    switches = sum(1 for a, b in zip(tids, tids[1:]) if a != b)
    return {
        "n_frames": n_frames,
        "detected": sum(1 for b in cand_out["boxes"][:n_frames] if b is not None),
        "unique_ids": uniq_ids,
        "id_switches": switches,
        "bbox_iou_med": round(float(np.median(ious)), 5) if ious else 0.0,
        "kpt_px_med": round(float(np.median(px_drifts)), 3) if px_drifts else 0.0,
        "kpt_px_p95": round(float(np.percentile(px_drifts, 95)), 3) if px_drifts else 0.0,
        "kpt_px_max": round(float(np.max(px_drifts)), 3) if px_drifts else 0.0,
        "kpt_norm_med": round(float(np.median(norm_drifts)), 4) if norm_drifts else 0.0,
        "kpt_norm_p95": round(float(np.percentile(norm_drifts, 95)), 4) if norm_drifts else 0.0,
    }


def _collect_validate_videos():
    _, val_root = resolve_data_paths()
    subset_77_stems = set()
    videos = []
    for cat in ("With_Coat", "Without_Coat", "OOD"):
        cat_dir = os.path.join(val_root, cat)
        ds = ActionDataset(root_dir=".", action_folders=[cat_dir], clip_length=50, mode="test")
        for i in range(len(ds)):
            src_xml = ds[i][2]
            subset_77_stems.add((cat, os.path.splitext(os.path.basename(src_xml))[0]))
        gt = 0 if cat == "OOD" else 1
        for vp in sorted(glob.glob(os.path.join(cat_dir, "**", "*.mp4"), recursive=True)):
            cap = cv2.VideoCapture(vp)
            n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if n_f < 50:
                continue
            stem = os.path.splitext(os.path.basename(vp))[0]
            videos.append({
                "path": vp,
                "cat": cat,
                "gt": gt,
                "in_77": (cat, stem) in subset_77_stems,
                "n_frames": n_f,
            })
    return videos


def _compute_cls_metrics(y_true, y_pred, tiers):
    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_t, y_p, average="binary", zero_division=0)
    acc = accuracy_score(y_t, y_p)
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    t_arr = np.array(tiers)
    return {
        "n_videos": int(len(y_t)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": round(float(prec * 100), 2),
        "recall": round(float(rec * 100), 2),
        "f1": round(float(f1 * 100), 2),
        "accuracy": round(float(acc * 100), 2),
        "t1_pct": round(float((t_arr == 1).mean() * 100), 1),
        "t2_pct": round(float((t_arr == 2).mean() * 100), 1),
        "t3_pct": round(float((t_arr == 3).mean() * 100), 1),
    }


def eval_stage2b_validate(tracker: Stage2aPoseTracker, stage2b: Stage2bStaircaseEngine, val_videos: list) -> dict:
    y_true_all, y_pred_all, tiers_all = [], [], []
    y_true_77, y_pred_77, tiers_77 = [], [], []

    for v in val_videos:
        kpts, _, _ = _extract_video_kpts(tracker, v["path"], use_crop_4_3=False)
        is_threat = False
        max_tier = 1
        for s in range(0, len(kpts) - 49, 25):
            _, tensor = tracker.preprocess_sliding_window(kpts[s : s + 50])
            res = stage2b.evaluate_clip(tensor)
            max_tier = max(max_tier, int(res["resolved_tier"]))
            if res["is_threat"]:
                is_threat = True
        pred = 1 if is_threat else 0
        y_true_all.append(v["gt"])
        y_pred_all.append(pred)
        tiers_all.append(max_tier)
        if v["in_77"]:
            y_true_77.append(v["gt"])
            y_pred_77.append(pred)
            tiers_77.append(max_tier)

    return {
        "all_mp4": _compute_cls_metrics(y_true_all, y_pred_all, tiers_all),
        "subset_77": _compute_cls_metrics(y_true_77, y_pred_77, tiers_77),
    }


def eval_stage2b_lab_segments(tracker: Stage2aPoseTracker, stage2b: Stage2bStaircaseEngine, seg_paths: list, base_seg_kpts: dict = None):
    seg_kpts = {}
    y_true, y_pred = [], []
    p1s, p2s, p3s = [], [], []
    norm_drifts = []

    for vp in seg_paths:
        name = os.path.basename(vp)
        gt = 1 if "_attack_" in name else 0
        kpts, _, _ = _extract_video_kpts(tracker, vp, use_crop_4_3=True)
        seg_kpts[name] = kpts

        if base_seg_kpts is not None and name in base_seg_kpts:
            bk = base_seg_kpts[name]
            n = min(len(bk), len(kpts))
            bn = normalize_skeleton_clip(bk[:n].copy())
            cn = normalize_skeleton_clip(kpts[:n].copy())
            valid = (np.any(bk[:n] != 0, axis=-1)) & (np.any(kpts[:n] != 0, axis=-1))
            if np.any(valid):
                norm_drifts.extend(np.linalg.norm(bn[valid] - cn[valid], axis=-1).tolist())

        best_alarm = False
        best_p1, best_p2, best_p3 = 0.0, 0.0, 0.0
        for s in range(0, max(1, len(kpts) - 49), 10):
            w = kpts[s : s + 50]
            if len(w) < 50:
                break
            _, tensor = tracker.preprocess_sliding_window(w)
            res = stage2b.evaluate_clip(tensor)
            best_p1 = max(best_p1, float(res["tier1_prob"]))
            if res["tier2_prob"] is not None:
                best_p2 = max(best_p2, float(res["tier2_prob"]))
            if res["tier3_prob"] is not None:
                best_p3 = max(best_p3, float(res["tier3_prob"]))
            if res["is_threat"]:
                best_alarm = True
        y_true.append(gt)
        y_pred.append(1 if best_alarm else 0)
        p1s.append(best_p1)
        p2s.append(best_p2)
        p3s.append(best_p3)

    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(y_t, y_p, average="binary", zero_division=0)
    return {
        "n_clips": len(seg_paths),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "attack_recall": round(float(tp / max(tp + fn, 1) * 100), 2),
        "normal_fa": round(float(fp / max(fp + tn, 1) * 100), 2),
        "precision": round(float(prec * 100), 2),
        "f1": round(float(f1 * 100), 2),
        "p1_med": round(float(np.median(p1s)), 4),
        "p2_med": round(float(np.median(p2s)), 4),
        "p3_med": round(float(np.median(p3s)), 4),
        "kpt_norm_med": round(float(np.median(norm_drifts)), 4) if norm_drifts else 0.0,
    }, seg_kpts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=str, default=os.path.join(REPO_DIR, "results", "amp_edge_speed", "stage2a_yolo26n_vs_26s_bench.json"))
    parser.add_argument("--oracle-engine", type=str, default=os.path.join(REPO_DIR, "weights", "yolo26x-pose.engine"))
    parser.add_argument("--only", nargs="*", default=None, help="Run only these model labels and merge into existing --out-json")
    args = parser.parse_args()

    out_json = args.out_json if os.path.isabs(args.out_json) else os.path.join(REPO_DIR, args.out_json)
    oracle_path = args.oracle_engine if os.path.isabs(args.oracle_engine) else os.path.join(REPO_DIR, args.oracle_engine)

    val_videos = _collect_validate_videos()
    seg_paths = sorted(glob.glob(os.path.join(REPO_DIR, "data", "lab_recordings", "2026-10-31", "segments", "*.avi")))
    take002_path = os.path.join(REPO_DIR, "data", "lab_recordings", "2026-10-31", "raw", "002_checkerboard_142846.avi")
    print(f"[BENCH] Validate videos={len(val_videos)} (77-subset={sum(1 for v in val_videos if v['in_77'])}), Lab segments={len(seg_paths)}", flush=True)

    take002_oracle = None
    if oracle_path and os.path.exists(oracle_path):
        print(f"[ORACLE] Extracting Take 002 (300f) via {os.path.basename(oracle_path)}...", flush=True)
        oracle_trk = Stage2aPoseTracker(weights_path=oracle_path)
        ok_k, ok_b, ok_t = _extract_video_kpts(oracle_trk, take002_path, use_crop_4_3=True, max_frames=300)
        take002_oracle = {"kpts": ok_k, "boxes": ok_b, "tids": ok_t}
        del oracle_trk
        torch.cuda.empty_cache()

    stage2b = Stage2bStaircaseEngine(backend="tensorrt")
    results = {}
    take002_base = None
    base_seg_kpts = None

    active_models = [spec for spec in MODELS if os.path.exists(os.path.join(REPO_DIR, spec["engine"]))]
    if args.only:
        only_set = set(args.only)
        if os.path.exists(out_json):
            with open(out_json, "r", encoding="utf-8") as f:
                results = json.load(f)
        base_engine = os.path.join(REPO_DIR, "weights", "yolo26s-pose.engine")
        print(f"[BASE REF] Extracting Take 002 & lab segment refs via {os.path.basename(base_engine)}...", flush=True)
        base_trk = Stage2aPoseTracker(weights_path=base_engine)
        bk, bb, bt = _extract_video_kpts(base_trk, take002_path, use_crop_4_3=True, max_frames=300)
        take002_base = {"kpts": bk, "boxes": bb, "tids": bt}
        base_seg_kpts = {
            os.path.basename(vp): _extract_video_kpts(base_trk, vp, use_crop_4_3=True)[0]
            for vp in seg_paths
        }
        del base_trk
        torch.cuda.empty_cache()
        active_models = [spec for spec in active_models if spec["label"] in only_set]
    print(f"[BENCH] Active models={len(active_models)}/{len(MODELS)}", flush=True)

    for spec in active_models:
        label = spec["label"]
        engine_path = os.path.join(REPO_DIR, spec["engine"])
        print(f"\n==================== {label} ====================", flush=True)

        comp = count_model_complexity(spec["pt"])
        size_mb = round(os.path.getsize(engine_path) / (1024 * 1024), 2)
        prof = inspect_engine_layers(engine_path)
        lat_b1 = bench_gpu_latency(engine_path, task="pose")

        b10_path = ensure_pose_b10_engine(spec)
        r_b1 = bench_trt_b_engine(engine_path)
        r_b10 = bench_trt_b_engine(b10_path)
        r_b10["est_orin_b1_ms"] = round(r_b10["mean_ms"] * (1700.0 / 625.0), 2)

        tracker = Stage2aPoseTracker(weights_path=engine_path)
        t002_k, t002_b, t002_t = _extract_video_kpts(tracker, take002_path, use_crop_4_3=True, max_frames=300)
        t002_out = {"kpts": t002_k, "boxes": t002_b, "tids": t002_t}
        if take002_base is None:
            take002_base = t002_out
        parity_300 = compute_take002_parity(take002_base, t002_out, 300)
        parity_150 = compute_take002_parity(take002_base, t002_out, 150)
        parity_300_vs_26x = compute_take002_parity(take002_oracle, t002_out, 300) if take002_oracle is not None else None

        val_res = eval_stage2b_validate(tracker, stage2b, val_videos)
        seg_res, seg_k = eval_stage2b_lab_segments(tracker, stage2b, seg_paths, base_seg_kpts)
        if base_seg_kpts is None:
            base_seg_kpts = seg_k

        results[label] = {
            "complexity": comp,
            "engine_size_mb": size_mb,
            "trt_profile": prof,
            "latency_b1_e2e": lat_b1,
            "proxy_b1": r_b1,
            "proxy_b10": r_b10,
            "take002_300": parity_300,
            "take002_150": parity_150,
            "take002_300_vs_26x": parity_300_vs_26x,
            "validate_stage2b": val_res,
            "lab_segments_stage2b": seg_res,
        }
        print(f"  Latency B=1 raw={r_b1['mean_ms']}ms | E2E={lat_b1['e2e_1920x1440_mean_ms']}ms | B=10={r_b10['mean_ms']}ms", flush=True)
        print(f"  Take002(300 vs 26s): {parity_300}", flush=True)
        if parity_300_vs_26x is not None:
            print(f"  Take002(300 vs 26x): {parity_300_vs_26x}", flush=True)
        print(f"  Validate(77): {val_res['subset_77']} | All({len(val_videos)}): {val_res['all_mp4']}", flush=True)
        print(f"  LabSegs(59):  {seg_res}", flush=True)

        del tracker
        torch.cuda.empty_cache()

    base_b1 = results["yolo26s-pose"]["proxy_b1"]["mean_ms"]
    base_b10 = results["yolo26s-pose"]["proxy_b10"]["mean_ms"]
    assert results["yolo26s-pose"]["proxy_b10"]["agg_fps"] > results["yolo26s-pose"]["proxy_b1"]["agg_fps"] * 1.5
    for r in results.values():
        r["proxy_b1"]["speedup_vs_s"] = round(base_b1 / r["proxy_b1"]["mean_ms"], 3)
        r["proxy_b10"]["speedup_vs_s"] = round(base_b10 / r["proxy_b10"]["mean_ms"], 3)

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {out_json}", flush=True)


if __name__ == "__main__":
    main()
