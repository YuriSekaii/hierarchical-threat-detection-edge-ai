"""
scripts/bench_stage1_yolo26x.py

Stage 1 Compute-Bound Scaling Benchmark on RTX 3090 (YOLO26x: 62.4G MACs = 9.3x YOLO26s).
Evaluates all 6 YOLO26x engines:
  1. yolo26x_fp16
  2. yolo26x_int8ptq
  3. yolo26x_int8qad
  4. yolo26x_pruned30_fp16
  5. yolo26x_pruned30_int8ptq
  6. yolo26x_pruned30_int8qad

Measures complexity (MACs, Params), TRT layer profile, B=1 raw TRT & E2E 1920x1440 latency
(with speedup vs yolo26x_fp16), Ground_Truth_Dataset sweep, and Lab Holdout + confuser FA.
"""

import glob
import json
import os
import sys

import torch
import torch_pruning as tp
from ultralytics import YOLO

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from scripts.bench_ampere_orin_proxy import bench_engine as bench_trt_raw
from scripts.bench_step2_int8 import bench_gpu_latency, eval_lab_holdout, sweep_gt
from scripts.quantize_stage1_ptq import inspect_engine_layers
from scripts.validate_stage1_ground_truth import GT_DATASET_DIR

OUT_JSON = os.path.join(REPO_DIR, "results", "amp_edge_speed", "stage1_yolo26x_scaling.json")

MODELS = [
    {
        "label": "yolo26x_fp16",
        "engine": "weights/stage1_yolo26x_fp16.engine",
        "pt": "weights/stage1_repro846_teachergtclean_p250.pt",
    },
    {
        "label": "yolo26x_int8ptq",
        "engine": "weights/stage1_yolo26x_int8ptq.engine",
        "pt": "weights/stage1_repro846_teachergtclean_p250.pt",
    },
    {
        "label": "yolo26x_int8qad",
        "engine": "weights/stage1_yolo26x_int8qad.engine",
        "pt": "weights/stage1_repro846_teachergtclean_p250.pt",
    },
    {
        "label": "yolo26x_pruned30_fp16",
        "engine": "weights/stage1_yolo26x_pruned30.engine",
        "pt": "weights/stage1_yolo26x_pruned30_best.pt",
    },
    {
        "label": "yolo26x_pruned30_int8ptq",
        "engine": "weights/stage1_yolo26x_pruned30_int8ptq.engine",
        "pt": "weights/stage1_yolo26x_pruned30_best.pt",
    },
    {
        "label": "yolo26x_pruned30_int8qad",
        "engine": "weights/stage1_yolo26x_pruned30_int8qad.engine",
        "pt": "weights/stage1_yolo26x_pruned30_best.pt",
    },
]


def count_complexity(pt_rel: str) -> dict:
    pt_path = os.path.join(REPO_DIR, pt_rel)
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt and "train_args" not in ckpt:
        m = ckpt["model"].cpu().float().eval()
    else:
        m = YOLO(pt_path, task="detect").model.cpu().float().eval()
    x = torch.randn(1, 3, 384, 640)
    macs, params = tp.utils.count_ops_and_params(m, x)
    return {"macs_g": round(macs / 1e9, 3), "params_m": round(params / 1e6, 3)}


def main():
    gt_images = sorted(glob.glob(os.path.join(GT_DATASET_DIR, "**", "*.jpg"), recursive=True))
    results = {}
    holdout_specs = []
    comp_cache = {}

    for spec in MODELS:
        label = spec["label"]
        ep = os.path.join(REPO_DIR, spec["engine"])
        assert os.path.exists(ep), f"Missing engine: {ep}"
        print(f"\n==================== {label} ====================", flush=True)

        if spec["pt"] not in comp_cache:
            comp_cache[spec["pt"]] = count_complexity(spec["pt"])
        comp = comp_cache[spec["pt"]]
        size_mb = round(os.path.getsize(ep) / (1024 * 1024), 2)
        prof = inspect_engine_layers(ep)

        raw_b1 = bench_trt_raw(ep, warmup=50, iters=300)
        lat_e2e = bench_gpu_latency(ep, task="detect")
        gt_sweep, _ = sweep_gt(ep, gt_images)

        best_c_str, _ = max(gt_sweep.items(), key=lambda kv: (kv[1]["f1"], kv[1]["recall"]))
        best_c = float(best_c_str)
        holdout_specs.append((f"{label}@0.20", ep, 0.20))
        if abs(best_c - 0.20) > 1e-6:
            holdout_specs.append((f"{label}@{best_c:.2f}", ep, best_c))

        results[label] = {
            "complexity": comp,
            "engine_size_mb": size_mb,
            "trt_profile": prof,
            "raw_b1": raw_b1,
            "latency": lat_e2e,
            "gt_sweep": gt_sweep,
            "best_f1_conf": best_c,
        }
        print(f"  Raw B=1={raw_b1['mean_ms']}ms ({raw_b1['agg_fps']} FPS) | E2E={lat_e2e['e2e_1920x1440_mean_ms']}ms", flush=True)
        print(f"  GT @0.20={gt_sweep['0.2']} | best@{best_c}={gt_sweep[best_c_str]}", flush=True)

    base_raw = results["yolo26x_fp16"]["raw_b1"]["mean_ms"]
    base_pure = results["yolo26x_fp16"]["latency"]["pure_gpu_mean_ms"]
    for r in results.values():
        r["raw_b1"]["speedup_vs_fp16"] = round(base_raw / r["raw_b1"]["mean_ms"], 3)
        r["latency"]["speedup_vs_fp16"] = round(base_pure / r["latency"]["pure_gpu_mean_ms"], 3)

    print(f"\n[LAB HOLDOUT] Running {len(holdout_specs)} specs...", flush=True)
    lab_summary = eval_lab_holdout(holdout_specs)
    for label in results:
        results[label]["lab_holdout"] = {
            k: v for k, v in lab_summary.items() if k.startswith(f"{label}@")
        }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
