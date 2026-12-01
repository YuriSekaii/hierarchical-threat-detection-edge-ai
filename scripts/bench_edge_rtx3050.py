"""
scripts/bench_edge_rtx3050.py

Portable Edge PC (RTX 3050, TensorRT 11.4) benchmark for all 31 Stage 1 & Stage 2a
ONNX blueprints (ZERO modelopt / torch_pruning imports required).
Compiles each ONNX blueprint to a local .engine, inspects TRT layer profile,
measures B=1 pure GPU TensorRT latency + E2E 1920x1440 latency, and saves
incrementally to JSON after every model.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np
import onnx
import tensorrt as trt
import torch
import ultralytics

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from scripts.record_takes import crop_4_3
from src.engine_builder import build_engine_from_onnx
from src.stage1_detector import Stage1WeaponDetector
from src.stage2a_pose_tracker import Stage2aPoseTracker

STAGE1_NAMES = {0: "hand_grip_knife", 1: "knife", 2: "phone"}
STAGE2A_NAMES = {0: "person"}

MODELS = [
    # Stage 1 YOLO26s (6)
    ("stage1_26s_fp16", "stage1", "stage1_repro846_kdgtclean_p250.onnx"),
    ("stage1_26s_int8ptq", "stage1", "stage1_repro846_kdgtclean_p250_int8ptq_fp16.onnx"),
    ("stage1_26s_int8qad_v2", "stage1", "stage1_repro846_kdgtclean_p250_int8qad_v2_fp16.onnx"),
    ("stage1_26s_pruned30_v2_fp16", "stage1", "stage1_repro846_kdgtclean_p250_pruned30_v2_fp16.onnx"),
    ("stage1_26s_pruned30_v2_int8ptq", "stage1", "stage1_repro846_kdgtclean_p250_pruned30_v2_int8ptq_fp16.onnx"),
    ("stage1_26s_pruned30_v2_int8qad", "stage1", "stage1_repro846_kdgtclean_p250_pruned30_v2_int8qad_fp16.onnx"),
    # Stage 1 YOLO26n (9)
    ("stage1_26n_kd26x_fp16", "stage1", "stage1_yolo26n_kd26x_fp16_fp16.onnx"),
    ("stage1_26n_pruned25_kd26x_fp16", "stage1", "stage1_yolo26n_pruned25_kd26x_fp16_fp16.onnx"),
    ("stage1_26n_kd26x_pruned25_fp16", "stage1", "stage1_yolo26n_kd26x_pruned25_fp16_fp16.onnx"),
    ("stage1_26n_kd26x_int8ptq", "stage1", "stage1_yolo26n_kd26x_int8ptq_fp16.onnx"),
    ("stage1_26n_pruned25_kd26x_int8ptq", "stage1", "stage1_yolo26n_pruned25_kd26x_int8ptq_fp16.onnx"),
    ("stage1_26n_kd26x_pruned25_int8ptq", "stage1", "stage1_yolo26n_kd26x_pruned25_int8ptq_fp16.onnx"),
    ("stage1_26n_kd26x_int8qad", "stage1", "stage1_yolo26n_kd26x_int8qad_fp16.onnx"),
    ("stage1_26n_pruned25_kd26x_int8qad", "stage1", "stage1_yolo26n_pruned25_kd26x_int8qad_fp16.onnx"),
    ("stage1_26n_kd26x_pruned25_int8qad", "stage1", "stage1_yolo26n_kd26x_pruned25_int8qad_fp16.onnx"),
    # Stage 2a YOLO26s-pose & YOLO26n-pose (16)
    ("stage2a_26s_fp16", "stage2a", "yolo26s-pose.onnx"),
    ("stage2a_26s_pruned30_fp16", "stage2a", "yolo26s-pose_pruned30_fp16.onnx"),
    ("stage2a_26s_int8ptq", "stage2a", "yolo26s-pose_int8ptq_fp16.onnx"),
    ("stage2a_26s_int8qad", "stage2a", "yolo26s-pose_int8qad_fp16.onnx"),
    ("stage2a_26n_stock_fp16", "stage2a", "yolo26n-pose.onnx"),
    ("stage2a_26n_kd26s_fp16", "stage2a", "yolo26n-pose_kd_fp16_fp16.onnx"),
    ("stage2a_26n_kd26x_fp16", "stage2a", "yolo26n-pose_kd26x_fp16_fp16.onnx"),
    ("stage2a_26n_int8ptq", "stage2a", "yolo26n-pose_int8ptq_fp16.onnx"),
    ("stage2a_26n_int8qad", "stage2a", "yolo26n-pose_int8qad_fp16.onnx"),
    ("stage2a_26n_kd26x_int8ptq", "stage2a", "yolo26n-pose_kd26x_int8ptq_fp16.onnx"),
    ("stage2a_26n_kd26x_int8qad", "stage2a", "yolo26n-pose_kd26x_int8qad_fp16.onnx"),
    ("stage2a_26n_pruned25_fp16", "stage2a", "yolo26n-pose_pruned25_fp16_fp16.onnx"),
    ("stage2a_26n_pruned25_kd26x_fp16", "stage2a", "yolo26n-pose_pruned25_kd26x_fp16_fp16.onnx"),
    ("stage2a_26n_kd26x_pruned25_fp16", "stage2a", "yolo26n-pose_kd26x_pruned25_fp16_fp16.onnx"),
    ("stage2a_26n_pruned25_int8ptq", "stage2a", "yolo26n-pose_pruned25_int8ptq_fp16.onnx"),
    ("stage2a_26n_pruned25_int8qad", "stage2a", "yolo26n-pose_pruned25_int8qad_fp16.onnx"),
]


def _build_weak_fp16_engine(onnx_path: str, engine_path: str, metadata: dict, workspace_gb: float = 1.0):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n" + "\n".join(errs))
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1024 ** 3)))
    config.set_flag(trt.BuilderFlag.FP16)
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TRT FP16 build failed for {onnx_path}")
    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)
    with open(engine_path, "wb") as f:
        meta_str = json.dumps(metadata)
        f.write(len(meta_str).to_bytes(4, byteorder="little", signed=True))
        f.write(meta_str.encode("utf-8"))
        f.write(serialized)
    dt = time.perf_counter() - t0
    print(f"[FP16 BUILD] {os.path.basename(onnx_path)} -> {os.path.basename(engine_path)} in {dt:.1f}s ({os.path.getsize(engine_path)/1048576:.2f} MB)", flush=True)


def compile_if_needed(onnx_path: str, engine_path: str, stage: str, label: str, workspace_gb: float = 1.0):
    m = onnx.load(onnx_path, load_external_data=False)
    in_type = m.graph.input[0].type.tensor_type.elem_type if m.graph.input else 1
    has_qdq = any(n.op_type == "QuantizeLinear" for n in m.graph.node)
    is_strongly_typed = (in_type == 10) or has_qdq

    task = "detect" if stage == "stage1" else "pose"
    meta = {
        "description": f"Edge Bench ({label})",
        "author": "Ultralytics",
        "version": ultralytics.__version__,
        "stride": 32,
        "task": task,
        "batch": 1,
        "imgsz": [384, 640],
        "names": STAGE1_NAMES if stage == "stage1" else STAGE2A_NAMES,
        "end2end": True,
    }
    if stage == "stage2a":
        meta["kpt_shape"] = [17, 3]

    if not os.path.exists(engine_path):
        if is_strongly_typed:
            build_engine_from_onnx(onnx_path=onnx_path, engine_path=engine_path, metadata=meta, workspace_gb=workspace_gb)
        else:
            _build_weak_fp16_engine(onnx_path, engine_path, meta, workspace_gb=workspace_gb)
    return is_strongly_typed, has_qdq


def load_engine_and_profile(engine_path: str):
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
        try:
            meta_len = int.from_bytes(f.read(4), byteorder="little")
            json.loads(f.read(meta_len).decode("utf-8"))
        except Exception:
            f.seek(0)
        engine = runtime.deserialize_cuda_engine(f.read())
    inspector = engine.create_engine_inspector()
    type_counts = Counter()
    reformat_cnt, fused_q_conv = 0, 0
    for i in range(engine.num_layers):
        raw = json.loads(inspector.get_layer_information(i, trt.LayerInformationFormat.JSON))
        if isinstance(raw, dict):
            lt = raw.get("LayerType", "UNKNOWN")
            nm = raw.get("Name", "")
        else:
            nm = str(raw)
            lt = "Reformat" if ("Reformatting" in nm or "reformat" in nm.lower()) else "Fused"
        type_counts[lt] += 1
        if "Reformat" in lt or "reformat" in nm.lower():
            reformat_cnt += 1
        if "weight_quantizer" in nm and "Conv" in nm:
            fused_q_conv += 1
    in_name = engine.get_tensor_name(0)
    in_dt = str(engine.get_tensor_dtype(in_name))
    profile = {
        "engine_mb": round(os.path.getsize(engine_path) / (1024 * 1024), 2),
        "total_layers": engine.num_layers,
        "reformat_layers": reformat_cnt,
        "fused_q_conv_layers": fused_q_conv,
        "input_dtype": in_dt,
    }
    return engine, profile


def bench_pure_gpu(engine, warmup: int = 50, iters: int = 300) -> dict:
    ctx = engine.create_execution_context()
    stream = torch.cuda.current_stream().cuda_stream
    bufs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        trt_dt = engine.get_tensor_dtype(name)
        dt = torch.float16 if trt_dt == trt.DataType.HALF else torch.float32
        t = torch.rand(shape, device="cuda:0", dtype=dt) if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else torch.empty(shape, device="cuda:0", dtype=dt)
        bufs[name] = t
        ctx.set_tensor_address(name, int(t.data_ptr()))

    for _ in range(warmup):
        ctx.execute_async_v3(stream)
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        ctx.execute_async_v3(stream)
        ends[i].record()
    torch.cuda.synchronize()

    times = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)], dtype=np.float64)
    mean_ms = float(times.mean())
    return {
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(float(np.median(times)), 4),
        "p95_ms": round(float(np.percentile(times, 95)), 4),
        "fps": round(1000.0 / mean_ms, 2),
    }


def load_sample_frames(n_frames: int = 30):
    candidates = [
        os.path.join(REPO_DIR, "data", "lab_recordings", "2026-10-31", "raw", "002_checkerboard_142846.avi"),
        os.path.join(REPO_DIR, "data", "lab_recordings", "2026-10-31", "calib", "002_checkerboard_142846.avi"),
    ]
    avi = next((p for p in candidates if os.path.exists(p)), candidates[0])
    cap = cv2.VideoCapture(avi)
    frames = []
    while len(frames) < n_frames:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(crop_4_3(fr))
    cap.release()
    assert frames, f"Could not read frames from {avi}"
    return frames


def bench_e2e(engine_path: str, stage: str, frames, warmup: int = 20, iters: int = 100) -> dict:
    if stage == "stage1":
        runner = Stage1WeaponDetector(weights_path=engine_path, conf_threshold=0.22, gpu_preprocess=False)
        fn = runner.detect_frame
    else:
        runner = Stage2aPoseTracker(weights_path=engine_path, gpu_preprocess=False)
        fn = runner.process_frame

    for i in range(warmup):
        _ = fn(frames[i % len(frames)])
    torch.cuda.synchronize()

    times = []
    for i in range(iters):
        fr = frames[i % len(frames)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = fn(fr)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "fps": round(1000.0 / mean_ms, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", type=str, default=os.path.join(REPO_DIR, "results", "amp_edge_speed", "rtx3050_bench", "onnx"))
    parser.add_argument("--engine-dir", type=str, default=os.path.join(REPO_DIR, "results", "amp_edge_speed", "rtx3050_bench", "engines"))
    parser.add_argument("--out-json", type=str, default=os.path.join(REPO_DIR, "results", "amp_edge_speed", "rtx3050_edge_bench.json"))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--workspace-gb", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.engine_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)

    payload = {
        "gpu_name": torch.cuda.get_device_name(0),
        "trt_version": trt.__version__,
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "models": {},
    }
    if os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            old = json.load(f)
        payload["models"] = old.get("models", {})

    frames = load_sample_frames(30)
    targets = [m for m in MODELS if (args.only is None or m[0] in args.only)]

    for label, stage, onnx_name in targets:
        onnx_path = os.path.join(args.onnx_dir, onnx_name)
        if not os.path.exists(onnx_path):
            print(f"[SKIP] Missing ONNX for {label}: {onnx_path}", flush=True)
            continue
        engine_path = os.path.join(args.engine_dir, f"{label}.engine")
        print(f"\n=== Benchmarking {label} ({stage}) ===", flush=True)
        is_st, has_qdq = compile_if_needed(onnx_path, engine_path, stage, label, workspace_gb=args.workspace_gb)
        engine, profile = load_engine_and_profile(engine_path)
        pure = bench_pure_gpu(engine)
        del engine
        torch.cuda.empty_cache()
        e2e = bench_e2e(engine_path, stage, frames)
        torch.cuda.empty_cache()

        rec = {
            "stage": stage,
            "onnx": onnx_name,
            "strongly_typed": is_st,
            "has_qdq": has_qdq,
            "trt_profile": profile,
            "pure_gpu_b1": pure,
            "e2e_1920x1440": e2e,
        }
        payload["models"][label] = rec
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(
            f"[DONE] {label}: B=1 pure={pure['mean_ms']:.3f}ms ({pure['fps']:.1f} FPS), "
            f"E2E={e2e['mean_ms']:.3f}ms ({e2e['fps']:.1f} FPS), "
            f"size={profile['engine_mb']}MB, q_conv={profile['fused_q_conv_layers']}, reformat={profile['reformat_layers']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
