"""
scripts/bench_cuda_graph_lab.py

Benchmarks Normal TensorRT (`execute_async_v3`) vs CUDA Graph (`torch.cuda.CUDAGraph`)
on the Lab PC (RTX 3090) across Stage 1, Stage 2a, and Stage 2b (`relabel_v1`) engines,
plus end-to-end 1920x1440 comparisons against current Ultralytics AutoBackend production code.
Verifies exact numerical parity between normal execution and CUDA Graph replay.
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import tensorrt as trt
import torch
from torchvision.ops import nms as tv_nms

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from scripts.record_takes import crop_4_3
from src.stage1_detector import Stage1WeaponDetector
from src.stage2a_pose_tracker import Stage2aPoseTracker
from src.stage2b_staircase import TensorRTActionModel

PURE_GPU_MODELS = [
    ("stage1_26n_kd26x_fp16", "S1", "stage1_yolo26n_kd26x_fp16.engine"),
    ("stage1_26n_kd26x_pruned25_fp16", "S1", "stage1_yolo26n_kd26x_pruned25_fp16.engine"),
    ("stage1_26s_fp16", "S1", "stage1_repro846_kdgtclean_p250.engine"),
    ("stage1_26s_pruned30_v2_fp16", "S1", "stage1_repro846_kdgtclean_p250_pruned30_v2.engine"),
    ("stage2a_26n_kd26x_fp16", "S2a", "yolo26n-pose_kd26x_fp16.engine"),
    ("stage2a_26n_kd26x_pruned25_fp16", "S2a", "yolo26n-pose_kd26x_pruned25_fp16.engine"),
    ("stage2a_26s_fp16", "S2a", "yolo26s-pose.engine"),
    ("stage2b_pc3d_tier3_relabel_v1", "S2b", "poseconv3d_tier3_relabel_v1.engine"),
    ("stage2b_pc3d_dt3_relabel_v1", "S2b", "poseconv3d_dt3_relabel_v1.engine"),
    ("stage2b_stgcn_relabel_v1", "S2b", "stgcn_relabel_v1.engine"),
]


def load_trt_engine(engine_path: str):
    logger = trt.Logger(trt.Logger.ERROR)
    with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
        try:
            meta_len = int.from_bytes(f.read(4), byteorder="little")
            json.loads(f.read(meta_len).decode("utf-8"))
        except Exception:
            f.seek(0)
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize engine: {engine_path}")
    return engine


def _trt_to_torch_dtype(trt_dt) -> torch.dtype:
    if trt_dt == trt.DataType.HALF:
        return torch.float16
    if trt_dt == trt.DataType.INT32:
        return torch.int32
    return torch.float32


class DirectTRTRunner:
    """Minimal zero-Ultralytics TensorRT runner with optional CUDA Graph capture."""

    def __init__(self, engine_path: str, device: str = "cuda:0", use_cuda_graph: bool = False):
        self.device = torch.device(device)
        self.use_cuda_graph = use_cuda_graph
        self.engine = load_trt_engine(engine_path)
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(device=self.device)
        self.inputs = {}
        self.outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dt = _trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
            buf = torch.zeros(shape, device=self.device, dtype=dt)
            self.context.set_tensor_address(name, int(buf.data_ptr()))
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs[name] = buf
            else:
                self.outputs[name] = buf
        self.input_name = next(iter(self.inputs))
        self.input_buf = self.inputs[self.input_name]
        self.graph = None
        if self.use_cuda_graph:
            self._capture_graph()

    def _capture_graph(self):
        # Warmup on dedicated non-default stream before capture.
        with torch.cuda.stream(self.stream):
            for _ in range(5):
                ok = self.context.execute_async_v3(self.stream.cuda_stream)
                if not ok:
                    raise RuntimeError("TRT warmup before CUDA Graph capture failed")
        self.stream.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            ok = self.context.execute_async_v3(self.stream.cuda_stream)
            if not ok:
                raise RuntimeError("TRT execute_async_v3 inside CUDA Graph capture failed")
        self.stream.synchronize()

    def run_inplace(self):
        if self.graph is not None:
            with torch.cuda.stream(self.stream):
                self.graph.replay()
        else:
            ok = self.context.execute_async_v3(self.stream.cuda_stream)
            if not ok:
                raise RuntimeError("TRT execute_async_v3 failed")

    def sync(self):
        self.stream.synchronize()


def _stats_ms(arr: np.ndarray) -> dict:
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "fps": round(1000.0 / mean_ms, 2),
    }


def bench_pure_gpu_model(engine_path: str, device: str, warmup: int = 50, iters: int = 300) -> dict:
    norm = DirectTRTRunner(engine_path, device=device, use_cuda_graph=False)
    graph = DirectTRTRunner(engine_path, device=device, use_cuda_graph=True)

    # Deterministic input for exact parity check between normal and CUDA Graph.
    torch.manual_seed(0)
    sample = torch.rand_like(norm.input_buf)
    torch.cuda.synchronize()
    with torch.cuda.stream(norm.stream):
        norm.input_buf.copy_(sample)
    norm.run_inplace()
    norm.sync()
    with torch.cuda.stream(graph.stream):
        graph.input_buf.copy_(sample)
    graph.run_inplace()
    graph.sync()
    max_abs_diff = 0.0
    for name in norm.outputs:
        diff = float((norm.outputs[name].float() - graph.outputs[name].float()).abs().max().item())
        max_abs_diff = max(max_abs_diff, diff)
    assert max_abs_diff < 1e-3, f"CUDA Graph parity mismatch on {engine_path}: max_abs_diff={max_abs_diff}"

    def _time_runner(runner: DirectTRTRunner):
        for _ in range(warmup):
            runner.run_inplace()
        runner.sync()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        wall = []
        for i in range(iters):
            t0 = time.perf_counter()
            starts[i].record(runner.stream)
            runner.run_inplace()
            ends[i].record(runner.stream)
            runner.sync()
            wall.append((time.perf_counter() - t0) * 1000.0)
        gpu = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)], dtype=np.float64)
        return _stats_ms(gpu), _stats_ms(np.array(wall, dtype=np.float64))

    norm_gpu, norm_wall = _time_runner(norm)
    graph_gpu, graph_wall = _time_runner(graph)
    return {
        "layers": norm.engine.num_layers,
        "engine_mb": round(os.path.getsize(engine_path) / (1024 * 1024), 2),
        "input_shape": list(norm.input_buf.shape),
        "input_dtype": str(norm.input_buf.dtype).replace("torch.", ""),
        "parity_max_abs_diff": max_abs_diff,
        "normal_gpu": norm_gpu,
        "normal_wall": norm_wall,
        "graph_gpu": graph_gpu,
        "graph_wall": graph_wall,
        "speedup_gpu_x": round(norm_gpu["mean_ms"] / graph_gpu["mean_ms"], 3),
        "speedup_wall_x": round(norm_wall["mean_ms"] / graph_wall["mean_ms"], 3),
    }


def cpu_letterbox_to_chw(frame_bgr: np.ndarray, dst_h: int = 384, dst_w: int = 640):
    h, w = frame_bgr.shape[:2]
    r = min(dst_h / h, dst_w / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (dst_w - new_w) / 2.0, (dst_h - new_h) / 2.0
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    bordered = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = bordered[:, :, ::-1]
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return chw, r, left, top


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


def bench_stage1_e2e(engine_path: str, frames, device: str, warmup: int = 20, iters: int = 100) -> dict:
    prod = Stage1WeaponDetector(weights_path=engine_path, conf_threshold=0.22, device=device, gpu_preprocess=False)
    direct_norm = DirectTRTRunner(engine_path, device=device, use_cuda_graph=False)
    direct_graph = DirectTRTRunner(engine_path, device=device, use_cuda_graph=True)

    # Pinned staging buffer avoids pageable H2D stalls and mirrors production C++/TRT deployment.
    pinned_u8 = torch.empty((1, 3, 384, 640), dtype=torch.uint8, pin_memory=True)
    gpu_u8 = torch.empty((1, 3, 384, 640), device=device, dtype=torch.uint8)
    scale = 1.0 / 255.0

    def run_direct(runner: DirectTRTRunner, frame: np.ndarray):
        chw, r, pad_x, pad_y = cpu_letterbox_to_chw(frame, 384, 640)
        pinned_u8[0].copy_(torch.from_numpy(chw))
        with torch.cuda.stream(runner.stream):
            gpu_u8.copy_(pinned_u8, non_blocking=True)
            runner.input_buf.copy_(gpu_u8.to(runner.input_buf.dtype).mul_(scale))
        runner.run_inplace()
        out = runner.outputs["output0"][0].float()
        runner.sync()
        # Filter knife class (id=1) above conf=0.22 and apply pixel-space NMS 0.50.
        keep_mask = (out[:, 4] >= 0.22) & (out[:, 5].long() == 1)
        if not keep_mask.any():
            return [], []
        sel = out[keep_mask]
        boxes = sel[:, :4].clone()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / r
        scores = sel[:, 4]
        if boxes.shape[0] > 1:
            keep = tv_nms(boxes, scores, 0.50)
            boxes, scores = boxes[keep], scores[keep]
        return boxes.cpu().numpy().tolist(), scores.cpu().numpy().tolist()

    # Parity check on sample frames.
    score_diffs = []
    box_diffs = []
    det_matches = 0
    for fr in frames[:15]:
        p = prod.predict(fr)
        db, ds = run_direct(direct_graph, fr)
        if len(p["scores"]) == len(ds):
            det_matches += 1
            for s1, s2 in zip(p["scores"], ds):
                score_diffs.append(abs(s1 - s2))
            for b1, b2 in zip(p["boxes"], db):
                box_diffs.append(float(np.max(np.abs(np.array(b1) - np.array(b2)))))

    def _time_fn(fn):
        for i in range(warmup):
            _ = fn(frames[i % len(frames)])
        torch.cuda.synchronize()
        ts = []
        for i in range(iters):
            fr = frames[i % len(frames)]
            t0 = time.perf_counter()
            _ = fn(fr)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return _stats_ms(np.array(ts, dtype=np.float64))

    prod_res = _time_fn(prod.predict)
    dn_res = _time_fn(lambda fr: run_direct(direct_norm, fr))
    dg_res = _time_fn(lambda fr: run_direct(direct_graph, fr))
    return {
        "parity_det_count_match": f"{det_matches}/15",
        "parity_max_score_diff": round(max(score_diffs), 6) if score_diffs else 0.0,
        "parity_max_box_px_diff": round(max(box_diffs), 4) if box_diffs else 0.0,
        "prod_autobackend": prod_res,
        "direct_trt_normal": dn_res,
        "direct_trt_cuda_graph": dg_res,
        "speedup_direct_graph_vs_prod_x": round(prod_res["mean_ms"] / dg_res["mean_ms"], 3),
    }


def bench_stage2a_e2e(engine_path: str, frames, device: str, warmup: int = 20, iters: int = 100) -> dict:
    prod = Stage2aPoseTracker(weights_path=engine_path, device=device, gpu_preprocess=False)
    direct_norm = DirectTRTRunner(engine_path, device=device, use_cuda_graph=False)
    direct_graph = DirectTRTRunner(engine_path, device=device, use_cuda_graph=True)

    pinned_u8 = torch.empty((1, 3, 384, 640), dtype=torch.uint8, pin_memory=True)
    gpu_u8 = torch.empty((1, 3, 384, 640), device=device, dtype=torch.uint8)
    scale = 1.0 / 255.0

    def run_direct(runner: DirectTRTRunner, frame: np.ndarray):
        chw, r, pad_x, pad_y = cpu_letterbox_to_chw(frame, 384, 640)
        pinned_u8[0].copy_(torch.from_numpy(chw))
        with torch.cuda.stream(runner.stream):
            gpu_u8.copy_(pinned_u8, non_blocking=True)
            runner.input_buf.copy_(gpu_u8.to(runner.input_buf.dtype).mul_(scale))
        runner.run_inplace()
        out = runner.outputs["output0"][0].float()
        runner.sync()
        keep = out[:, 4] >= 0.25
        if not keep.any():
            return np.zeros((17, 2), dtype=np.float32), None
        sel = out[keep][0]
        box = sel[:4].cpu().numpy()
        box[[0, 2]] = (box[[0, 2]] - pad_x) / r
        box[[1, 3]] = (box[[1, 3]] - pad_y) / r
        kpts = sel[6:].view(17, 3)[:, :2].cpu().numpy()
        valid = (kpts[:, 0] > 0) | (kpts[:, 1] > 0)
        kpts[valid, 0] = (kpts[valid, 0] - pad_x) / r
        kpts[valid, 1] = (kpts[valid, 1] - pad_y) / r
        return kpts, box.tolist()

    # Parity check on sample frames.
    kpt_diffs = []
    for fr in frames[:15]:
        pk, pb, _ = prod.extract_actor_pose(fr)
        dk, db = run_direct(direct_graph, fr)
        if pb is not None and db is not None:
            kpt_diffs.append(float(np.median(np.linalg.norm(pk - dk, axis=-1))))

    def _time_fn(fn):
        for i in range(warmup):
            _ = fn(frames[i % len(frames)])
        torch.cuda.synchronize()
        ts = []
        for i in range(iters):
            fr = frames[i % len(frames)]
            t0 = time.perf_counter()
            _ = fn(fr)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return _stats_ms(np.array(ts, dtype=np.float64))

    prod_res = _time_fn(prod.extract_actor_pose)
    dn_res = _time_fn(lambda fr: run_direct(direct_norm, fr))
    dg_res = _time_fn(lambda fr: run_direct(direct_graph, fr))
    return {
        "parity_median_kpt_l2_px": round(float(np.median(kpt_diffs)), 4) if kpt_diffs else None,
        "prod_autobackend_bytetrack": prod_res,
        "direct_trt_normal_no_tracker": dn_res,
        "direct_trt_cuda_graph_no_tracker": dg_res,
        "speedup_direct_graph_vs_prod_x": round(prod_res["mean_ms"] / dg_res["mean_ms"], 3),
    }


def bench_stage2b_blend(device: str, warmup: int = 50, iters: int = 300) -> dict:
    wdir = os.path.join(REPO_DIR, "weights")
    specs = [
        ("pc3d_tier3", os.path.join(wdir, "poseconv3d_tier3_relabel_v1.engine"), "heatmap"),
        ("pc3d_dt3", os.path.join(wdir, "poseconv3d_dt3_relabel_v1.engine"), "heatmap"),
        ("stgcn", os.path.join(wdir, "stgcn_relabel_v1.engine"), "coords"),
    ]
    prod_models = [TensorRTActionModel(p, inp, device=device) for _, p, inp in specs]
    graph_models = [DirectTRTRunner(p, device=device, use_cuda_graph=True) for _, p, _ in specs]

    torch.manual_seed(0)
    hm = torch.rand((1, 17, 50, 56, 56), device=device, dtype=torch.float32)
    coords = torch.rand((1, 2, 50, 17, 1), device=device, dtype=torch.float32)

    def run_prod():
        l1, f1 = prod_models[0](hm)
        l2, f2 = prod_models[1](hm)
        l3, f3 = prod_models[2](coords)
        return (l1, f1), (l2, f2), (l3, f3)

    def run_graph():
        with torch.cuda.stream(graph_models[0].stream):
            graph_models[0].input_buf.copy_(hm)
        graph_models[0].run_inplace()
        with torch.cuda.stream(graph_models[1].stream):
            graph_models[1].input_buf.copy_(hm)
        graph_models[1].run_inplace()
        with torch.cuda.stream(graph_models[2].stream):
            graph_models[2].input_buf.copy_(coords)
        graph_models[2].run_inplace()
        for g in graph_models:
            g.sync()
        return [
            (g.outputs["logits"], g.outputs["feats"])
            for g in graph_models
        ]

    # Parity check.
    po = run_prod()
    go = run_graph()
    max_diff = max(
        max(float((p[0] - g[0]).abs().max().item()), float((p[1] - g[1]).abs().max().item()))
        for p, g in zip(po, go)
    )
    assert max_diff == 0.0, f"Stage 2b CUDA Graph parity mismatch: {max_diff}"

    def _time(fn):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return _stats_ms(np.array(ts, dtype=np.float64))

    prod_res = _time(run_prod)
    graph_res = _time(run_graph)
    return {
        "parity_max_abs_diff": max_diff,
        "prod_3model_blend": prod_res,
        "cuda_graph_3model_blend": graph_res,
        "speedup_x": round(prod_res["mean_ms"] / graph_res["mean_ms"], 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--e2e-iters", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(REPO_DIR, "results", "amp_edge_speed", "rtx3090_cuda_graph_bench.json"))
    args = ap.parse_args()

    wdir = os.path.join(REPO_DIR, "weights")
    report = {
        "gpu": torch.cuda.get_device_name(args.device),
        "tensorrt": trt.__version__,
        "torch": torch.__version__,
        "pure_gpu": {},
        "e2e": {},
    }

    print(f"=== Lab PC CUDA Graph Benchmark on {report['gpu']} (TRT {report['tensorrt']}) ===")
    print(f"{'Model':<34} {'Stage':<5} {'Layers':>6} {'Norm GPU':>10} {'Graph GPU':>10} {'GPU x':>7} {'Norm Wall':>10} {'Graph Wall':>11} {'Wall x':>7}")
    for label, stage, fname in PURE_GPU_MODELS:
        epath = os.path.join(wdir, fname)
        if not os.path.exists(epath):
            print(f"SKIP missing: {fname}")
            continue
        res = bench_pure_gpu_model(epath, device=args.device, warmup=args.warmup, iters=args.iters)
        res["stage"] = stage
        res["engine"] = fname
        report["pure_gpu"][label] = res
        print(
            f"{label:<34} {stage:<5} {res['layers']:>6} "
            f"{res['normal_gpu']['mean_ms']:>8.3f}ms {res['graph_gpu']['mean_ms']:>8.3f}ms {res['speedup_gpu_x']:>6.2f}x "
            f"{res['normal_wall']['mean_ms']:>8.3f}ms {res['graph_wall']['mean_ms']:>9.3f}ms {res['speedup_wall_x']:>6.2f}x"
        )

    frames = load_sample_frames(30)
    print("\n=== End-to-End 1920x1440 (crop_4_3) + Stage 2b 3-Model Blend ===")
    s1 = bench_stage1_e2e(os.path.join(wdir, "stage1_yolo26n_kd26x_fp16.engine"), frames, args.device, iters=args.e2e_iters)
    s2a = bench_stage2a_e2e(os.path.join(wdir, "yolo26n-pose_kd26x_fp16.engine"), frames, args.device, iters=args.e2e_iters)
    s2b = bench_stage2b_blend(args.device, warmup=args.warmup, iters=args.iters)
    report["e2e"] = {"stage1": s1, "stage2a": s2a, "stage2b": s2b}

    print(
        f"Stage 1 E2E : Prod={s1['prod_autobackend']['mean_ms']:.3f}ms | "
        f"DirectNorm={s1['direct_trt_normal']['mean_ms']:.3f}ms | "
        f"DirectGraph={s1['direct_trt_cuda_graph']['mean_ms']:.3f}ms "
        f"({s1['speedup_direct_graph_vs_prod_x']:.2f}x vs Prod, det_match={s1['parity_det_count_match']}, max_box_px={s1['parity_max_box_px_diff']})"
    )
    print(
        f"Stage 2a E2E: Prod(+BT)={s2a['prod_autobackend_bytetrack']['mean_ms']:.3f}ms | "
        f"DirectNorm={s2a['direct_trt_normal_no_tracker']['mean_ms']:.3f}ms | "
        f"DirectGraph={s2a['direct_trt_cuda_graph_no_tracker']['mean_ms']:.3f}ms "
        f"({s2a['speedup_direct_graph_vs_prod_x']:.2f}x vs Prod, med_kpt_l2={s2a['parity_median_kpt_l2_px']}px)"
    )
    print(
        f"Stage 2b 3x : Prod={s2b['prod_3model_blend']['mean_ms']:.3f}ms | "
        f"Graph={s2b['cuda_graph_3model_blend']['mean_ms']:.3f}ms "
        f"({s2b['speedup_x']:.2f}x, max_diff={s2b['parity_max_abs_diff']})"
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
