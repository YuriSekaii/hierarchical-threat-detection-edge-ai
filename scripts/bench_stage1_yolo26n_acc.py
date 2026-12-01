"""
scripts/bench_stage1_yolo26n_acc.py

Evaluate all 9 Stage 1 YOLO26n TensorRT engines on data/Ground_Truth_Dataset
(confidence sweep) and Lab Holdout + confusers, saving incrementally to JSON.
"""

import argparse
import glob
import json
import os
import sys

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from scripts.bench_step2_int8 import CONFS, eval_lab_holdout, sweep_gt
from scripts.validate_stage1_ground_truth import GT_DATASET_DIR

OUT_JSON = os.path.join(REPO_DIR, "results", "amp_edge_speed", "stage1_yolo26n_accuracy.json")

STEMS = [
    "stage1_yolo26n_kd26x_fp16",
    "stage1_yolo26n_pruned25_kd26x_fp16",
    "stage1_yolo26n_kd26x_pruned25_fp16",
    "stage1_yolo26n_kd26x_int8ptq",
    "stage1_yolo26n_pruned25_kd26x_int8ptq",
    "stage1_yolo26n_kd26x_pruned25_int8ptq",
    "stage1_yolo26n_kd26x_int8qad",
    "stage1_yolo26n_pruned25_kd26x_int8qad",
    "stage1_yolo26n_kd26x_pruned25_int8qad",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=str, default=OUT_JSON)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    payload = {}
    if os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            payload = json.load(f)

    gt_imgs = sorted(glob.glob(os.path.join(GT_DATASET_DIR, "**", "*.jpg"), recursive=True))
    targets = [s for s in STEMS if (args.only is None or s in args.only)]

    for stem in targets:
        eng = os.path.join(REPO_DIR, "weights", f"{stem}.engine")
        if not os.path.exists(eng):
            print(f"[SKIP] Missing engine: {eng}", flush=True)
            continue
        print(f"\n=== Evaluating {stem} ===", flush=True)
        gt_sweep, det = sweep_gt(eng, gt_imgs, confs=CONFS)
        del det
        best_c = max(gt_sweep.keys(), key=lambda c: gt_sweep[c]["f1"])
        lab_confs = sorted({0.20, 0.22, float(best_c)})
        lab = eval_lab_holdout([(f"{stem}@{c}", eng, c) for c in lab_confs])
        payload[stem] = {
            "engine": f"weights/{stem}.engine",
            "gt_sweep": gt_sweep,
            "best_gt_conf": float(best_c),
            "lab_holdout": lab,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(
            f"[SAVED] {stem}: GT@0.20 F1={gt_sweep['0.2']['f1']:.2f}% R={gt_sweep['0.2']['recall']:.2f}% "
            f"| best@{best_c} F1={gt_sweep[best_c]['f1']:.2f}% R={gt_sweep[best_c]['recall']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
