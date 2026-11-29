"""
scripts/bench_ampere_orin_proxy.py

Simulates compute-bound Ampere edge scaling (Jetson Orin Nano ~32 TC proxy) on the Lab PC's
RTX 3090 (328 TCs) by building static batch=10 (32.8 TCs/image) TensorRT engines in
results/amp_edge_speed/proxy_b10/ (leaving weights/ untouched) and comparing B=1 vs B=10.
"""

import json
import os
import sys
import time

import modelopt.onnx.autocast as moa
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.nn import TensorQuantizer
import onnx
import tensorrt as trt
import torch
from ultralytics import YOLO

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from scripts.quantize_stage1_ptq import (
    build_entropy_int8_config,
    inspect_engine_layers,
    lock_sensitive_layers_fp16,
    patch_residual_add_quantizers,
)
from src.engine_builder import build_engine_from_onnx

PROXY_DIR = os.path.join(REPO_DIR, "results", "amp_edge_speed", "proxy_b10")

MODELS = [
    {
        "label": "fp16_baseline",
        "pt": "weights/stage1_repro846_kdgtclean_p250.pt",
        "calib": None,
        "b1_engine": "weights/stage1_repro846_kdgtclean_p250.engine",
        "task": "detect",
    },
    {
        "label": "int8_ptq",
        "pt": "weights/stage1_repro846_kdgtclean_p250.pt",
        "calib": "weights/stage1_repro846_kdgtclean_p250_int8ptq_calib.pt",
        "b1_engine": "weights/stage1_repro846_kdgtclean_p250_int8ptq.engine",
        "task": "detect",
    },
    {
        "label": "pruned30_v2_fp16",
        "pt": "weights/stage1_repro846_kdgtclean_p250_pruned30_v2_best.pt",
        "calib": None,
        "b1_engine": "weights/stage1_repro846_kdgtclean_p250_pruned30_v2.engine",
        "task": "detect",
    },
    {
        "label": "pruned30_v2_int8qad",
        "pt": "weights/stage1_repro846_kdgtclean_p250_pruned30_v2_best.pt",
        "calib": "weights/stage1_repro846_kdgtclean_p250_pruned30_v2_int8qad_best.pt",
        "b1_engine": "weights/stage1_repro846_kdgtclean_p250_pruned30_v2_int8qad.engine",
        "task": "detect",
    },
    {
        "label": "stage2a_pose_fp16",
        "pt": "weights/yolo26s-pose.pt",
        "calib": None,
        "b1_engine": "weights/yolo26s-pose.engine",
        "task": "pose",
    },
]

_TRT_TO_TORCH = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT32: torch.int32,
    trt.DataType.INT8: torch.int8,
    trt.DataType.BOOL: torch.bool,
}


def load_trt_engine(engine_path: str, runtime: trt.Runtime) -> trt.ICudaEngine:
    with open(engine_path, "rb") as f:
        try:
            meta_len = int.from_bytes(f.read(4), byteorder="little")
            json.loads(f.read(meta_len).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            f.seek(0)
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize engine: {engine_path}")
    return engine


def ensure_b10_engine(spec: dict) -> str:
    os.makedirs(PROXY_DIR, exist_ok=True)
    label = spec["label"]
    b10_engine = os.path.join(PROXY_DIR, f"{label}_b10.engine")
    if os.path.exists(b10_engine):
        return b10_engine

    pt_path = os.path.join(REPO_DIR, spec["pt"])
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        nn_model = ckpt["model"].cpu().float().eval()
        names = ckpt.get("names", {0: "hand_grip_knife", 1: "knife", 2: "phone"})
    else:
        yolo = YOLO(pt_path, task=spec["task"])
        nn_model = yolo.model.cpu().float().eval()
        names = yolo.names if isinstance(yolo.names, dict) else dict(enumerate(yolo.names))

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
            nn_model,
            dummy,
            fp32_onnx,
            opset_version=17,
            input_names=["images"],
            output_names=["output0"],
            do_constant_folding=True,
        )

    mp = moa.convert_to_mixed_precision(
        onnx_path=fp32_onnx,
        low_precision_type="fp16",
        data_max=2048,
        keep_io_types=False,
        providers=["cpu"],
    )
    onnx.save(mp, fp16_onnx)

    meta = {
        "description": f"Ampere B=10 Proxy ({label})",
        "author": "Ultralytics",
        "version": "8.4.9",
        "stride": 32,
        "task": spec["task"],
        "batch": 10,
        "imgsz": [384, 640],
        "names": names,
        "end2end": True,
    }
    if spec["task"] == "pose":
        meta["kpt_shape"] = [17, 3]

    build_engine_from_onnx(onnx_path=fp16_onnx, engine_path=b10_engine, metadata=meta, workspace_gb=2.0)
    return b10_engine


def bench_engine(engine_path: str, warmup: int = 50, iters: int = 300):
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = load_trt_engine(engine_path, runtime)
    ctx = engine.create_execution_context()
    stream = torch.cuda.current_stream().cuda_stream

    out_tensors = []
    bufs = []
    batch_size = 1
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(int(d) for d in engine.get_tensor_shape(name))
        dtype = _TRT_TO_TORCH[engine.get_tensor_dtype(name)]
        is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
        if is_input:
            batch_size = shape[0]
            t = torch.rand(shape, device="cuda:0", dtype=torch.float32).to(dtype)
        else:
            t = torch.empty(shape, device="cuda:0", dtype=dtype)
            out_tensors.append(t)
        ctx.set_tensor_address(name, t.data_ptr())
        bufs.append(t)

    for _ in range(warmup):
        ctx.execute_async_v3(stream)
    torch.cuda.synchronize()

    ev_start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev_start[i].record()
        ctx.execute_async_v3(stream)
        ev_end[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(ev_start, ev_end))
    assert torch.isfinite(out_tensors[0]).all(), f"Non-finite output in {engine_path}"

    mean_ms = sum(times) / len(times)
    med_ms = times[len(times) // 2]
    agg_fps = (1000.0 * batch_size) / mean_ms

    del bufs, out_tensors, ctx, engine, runtime
    torch.cuda.empty_cache()
    return {
        "batch": batch_size,
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(med_ms, 4),
        "per_img_ms": round(mean_ms / batch_size, 4),
        "agg_fps": round(agg_fps, 1),
    }


def main():
    all_res = {}
    for spec in MODELS:
        label = spec["label"]
        print(f"\n[PROXY] === {label} ===", flush=True)
        b1_path = os.path.join(REPO_DIR, spec["b1_engine"])
        b10_path = ensure_b10_engine(spec)
        prof = inspect_engine_layers(b10_path)
        r_b1 = bench_engine(b1_path)
        r_b10 = bench_engine(b10_path)
        r_b10["est_orin_b1_ms"] = round(r_b10["mean_ms"] * (1700.0 / 625.0), 2)
        all_res[label] = {"b1": r_b1, "b10": r_b10, "b10_profile": prof}
        print(f"  B=1: {r_b1} | B=10: {r_b10}", flush=True)

    fp16 = all_res["fp16_baseline"]
    assert fp16["b10"]["agg_fps"] > fp16["b1"]["agg_fps"] * 1.5, (
        f"Batch=10 did not saturate GPU: B=1 {fp16['b1']['agg_fps']} vs B=10 {fp16['b10']['agg_fps']}"
    )

    for label, res in all_res.items():
        res["b1"]["speedup_vs_fp16"] = round(fp16["b1"]["mean_ms"] / res["b1"]["mean_ms"], 3)
        res["b10"]["speedup_vs_fp16"] = round(fp16["b10"]["mean_ms"] / res["b10"]["mean_ms"], 3)

    out_path = os.path.join(REPO_DIR, "results", "amp_edge_speed", "ampere_orin_proxy.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)

    print("\n| Model | B=1 RTX 3090 (ms / FPS / vs FP16) | B=10 Compute-Bound ~32.8 TC/img (batch ms / per-img ms / Agg FPS / vs FP16 / Est Orin ms) |")
    print("|---|---|---|")
    for label, res in all_res.items():
        r1, r10 = res["b1"], res["b10"]
        print(
            f"| {label} | {r1['mean_ms']:.3f} ms / {r1['agg_fps']:.1f} / {r1['speedup_vs_fp16']:.2f}x | "
            f"{r10['mean_ms']:.3f} ms / {r10['per_img_ms']:.3f} ms / {r10['agg_fps']:.1f} / **{r10['speedup_vs_fp16']:.2f}x** / ~{r10['est_orin_b1_ms']:.1f} ms |"
        )
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
