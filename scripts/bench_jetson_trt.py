"""
scripts/bench_jetson_trt.py

Stdlib-only Python 3.8+ benchmark for Jetson AGX Orin using TensorRT 8.5.2 trtexec.
Builds TensorRT engines from Opset-17 ONNX blueprints and measures pure GPU B=1
latency both normally and with --useCudaGraph across Stage 1 (15), Stage 2a (16),
and Stage 2b (3) = 34 models total.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

MODELS = [
    # Stage 1 YOLO26s (6)
    ("stage1_26s_fp16", "stage1", "stage1_repro846_kdgtclean_p250.onnx", False),
    ("stage1_26s_int8ptq", "stage1", "stage1_repro846_kdgtclean_p250_int8ptq_fp32.onnx", True),
    ("stage1_26s_int8qad_v2", "stage1", "stage1_repro846_kdgtclean_p250_int8qad_v2_fp32.onnx", True),
    ("stage1_26s_pruned30_v2_fp16", "stage1", "stage1_repro846_kdgtclean_p250_pruned30_v2_fp32.onnx", False),
    ("stage1_26s_pruned30_v2_int8ptq", "stage1", "stage1_repro846_kdgtclean_p250_pruned30_v2_int8ptq_fp32.onnx", True),
    ("stage1_26s_pruned30_v2_int8qad", "stage1", "stage1_repro846_kdgtclean_p250_pruned30_v2_int8qad_fp32.onnx", True),
    # Stage 1 YOLO26n (9)
    ("stage1_26n_kd26x_fp16", "stage1", "stage1_yolo26n_kd26x_fp16_fp32.onnx", False),
    ("stage1_26n_pruned25_kd26x_fp16", "stage1", "stage1_yolo26n_pruned25_kd26x_fp16_fp32.onnx", False),
    ("stage1_26n_kd26x_pruned25_fp16", "stage1", "stage1_yolo26n_kd26x_pruned25_fp16_fp32.onnx", False),
    ("stage1_26n_kd26x_int8ptq", "stage1", "stage1_yolo26n_kd26x_int8ptq_fp32.onnx", True),
    ("stage1_26n_pruned25_kd26x_int8ptq", "stage1", "stage1_yolo26n_pruned25_kd26x_int8ptq_fp32.onnx", True),
    ("stage1_26n_kd26x_pruned25_int8ptq", "stage1", "stage1_yolo26n_kd26x_pruned25_int8ptq_fp32.onnx", True),
    ("stage1_26n_kd26x_int8qad", "stage1", "stage1_yolo26n_kd26x_int8qad_fp32.onnx", True),
    ("stage1_26n_pruned25_kd26x_int8qad", "stage1", "stage1_yolo26n_pruned25_kd26x_int8qad_fp32.onnx", True),
    ("stage1_26n_kd26x_pruned25_int8qad", "stage1", "stage1_yolo26n_kd26x_pruned25_int8qad_fp32.onnx", True),
    # Stage 2a YOLO26s-pose & YOLO26n-pose (16)
    ("stage2a_26s_fp16", "stage2a", "yolo26s-pose.onnx", False),
    ("stage2a_26s_pruned30_fp16", "stage2a", "yolo26s-pose_pruned30_fp32.onnx", False),
    ("stage2a_26s_int8ptq", "stage2a", "yolo26s-pose_int8ptq_fp32.onnx", True),
    ("stage2a_26s_int8qad", "stage2a", "yolo26s-pose_int8qad_fp32.onnx", True),
    ("stage2a_26n_stock_fp16", "stage2a", "yolo26n-pose.onnx", False),
    ("stage2a_26n_kd26s_fp16", "stage2a", "yolo26n-pose_kd_fp16_fp32.onnx", False),
    ("stage2a_26n_kd26x_fp16", "stage2a", "yolo26n-pose_kd26x_fp16_fp32.onnx", False),
    ("stage2a_26n_int8ptq", "stage2a", "yolo26n-pose_int8ptq_fp32.onnx", True),
    ("stage2a_26n_int8qad", "stage2a", "yolo26n-pose_int8qad_fp32.onnx", True),
    ("stage2a_26n_kd26x_int8ptq", "stage2a", "yolo26n-pose_kd26x_int8ptq_fp32.onnx", True),
    ("stage2a_26n_kd26x_int8qad", "stage2a", "yolo26n-pose_kd26x_int8qad_fp32.onnx", True),
    ("stage2a_26n_pruned25_fp16", "stage2a", "yolo26n-pose_pruned25_fp16_fp32.onnx", False),
    ("stage2a_26n_pruned25_kd26x_fp16", "stage2a", "yolo26n-pose_pruned25_kd26x_fp16_fp32.onnx", False),
    ("stage2a_26n_kd26x_pruned25_fp16", "stage2a", "yolo26n-pose_kd26x_pruned25_fp16_fp32.onnx", False),
    ("stage2a_26n_pruned25_int8ptq", "stage2a", "yolo26n-pose_pruned25_int8ptq_fp32.onnx", True),
    ("stage2a_26n_pruned25_int8qad", "stage2a", "yolo26n-pose_pruned25_int8qad_fp32.onnx", True),
    # Stage 2b Champion 2 3-Model FP16 Cascade (3)
    ("stage2b_pc3d_tier3", "stage2b", "poseconv3d_downscale_tier3.onnx", False),
    ("stage2b_pc3d_dt3", "stage2b", "poseconv3d_distill_dt3.onnx", False),
    ("stage2b_stgcn", "stage2b", "stgcn.onnx", False),
]


def _extract_stats(line: str) -> dict:
    out = {}
    for key, pat in [
        ("min_ms", r"min\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        ("max_ms", r"max\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        ("mean_ms", r"mean\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        ("median_ms", r"median\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        ("p95_ms", r"percentile\(95%\)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        ("p99_ms", r"percentile\(99%\)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
    ]:
        m = re.search(pat, line)
        if m:
            out[key] = round(float(m.group(1)), 4)
    return out


def parse_trtexec_output(text: str) -> dict:
    """Parse Throughput, Latency, Enqueue Time, and GPU Compute Time from trtexec output."""
    res = {}
    m_qps = re.findall(r"Throughput:\s*([0-9]+(?:\.[0-9]+)?)\s*qps", text)
    if m_qps:
        res["throughput_qps"] = round(float(m_qps[-1]), 2)

    m_lat = re.findall(r"\[I\]\s+Latency:\s*([^\n]+)", text)
    if m_lat:
        for k, v in _extract_stats(m_lat[-1]).items():
            res[f"latency_{k}"] = v

    m_enq = re.findall(r"\[I\]\s+Enqueue Time:\s*([^\n]+)", text)
    if m_enq:
        for k, v in _extract_stats(m_enq[-1]).items():
            res[f"enqueue_{k}"] = v

    m_gpu = re.findall(r"\[I\]\s+GPU Compute Time:\s*([^\n]+)", text)
    if m_gpu:
        for k, v in _extract_stats(m_gpu[-1]).items():
            res[f"gpu_compute_{k}"] = v

    if res.get("gpu_compute_mean_ms"):
        res["gpu_fps"] = round(1000.0 / res["gpu_compute_mean_ms"], 2)
    return res


def parse_layer_info(layer_json_path: str) -> dict:
    """Parse TensorRT --exportLayerInfo JSON (list or dict with Layers)."""
    if not os.path.exists(layer_json_path):
        return {"total_layers": None, "reformat_layers": None, "int8_layers": None}
    with open(layer_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    layers = raw.get("Layers", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    reformat_cnt = 0
    int8_cnt = 0
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        name = str(layer.get("Name", ""))
        ltype = str(layer.get("LayerType", ""))
        tactic = str(layer.get("TacticName", ""))
        prec = str(layer.get("Precision", ""))
        metadata = str(layer.get("Metadata", ""))
        blob = " ".join([name, ltype, tactic, prec, metadata]).lower()
        if "reformat" in blob:
            reformat_cnt += 1
        if "int8" in prec.lower() or "int8" in tactic.lower() or ("weight_quantizer" in name and "conv" in name.lower()):
            int8_cnt += 1
    return {
        "total_layers": len(layers),
        "reformat_layers": reformat_cnt,
        "int8_layers": int8_cnt,
    }


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().replace("\x00", "").strip()
    except Exception:
        return ""


def get_system_metadata(trtexec_bin: str, env: dict) -> dict:
    board = _read_text("/proc/device-tree/model") or "unknown"
    l4t = _read_text("/etc/nv_tegra_release") or "unknown"
    power = "unknown"
    try:
        p = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5)
        if p.returncode == 0 and p.stdout.strip():
            power = " | ".join(line.strip() for line in p.stdout.splitlines() if "POWER_MODEL" in line or "MODE_" in line or line.strip().isdigit())
            if not power:
                power = p.stdout.strip().splitlines()[0]
    except Exception:
        pass
    trt_ver = "unknown"
    try:
        p = subprocess.run([trtexec_bin, "--version"], capture_output=True, text=True, env=env, timeout=10)
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        m = re.search(r"TensorRT[^\n\r]*", out)
        if m:
            trt_ver = m.group(0).strip()
    except Exception:
        pass
    return {
        "board_model": board,
        "l4t_release": l4t,
        "power_mode": power,
        "trt_version": trt_ver,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def run_cmd(cmd: list, env: dict, log_path: str) -> str:
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(proc.stdout or "")
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-30:])
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{tail}")
    return proc.stdout or ""


def run_self_test():
    sample_log = """
[12/01/2026-13:30:00] [I] === Performance summary ===
[12/01/2026-13:30:00] [I] Throughput: 412.55 qps
[12/01/2026-13:30:00] [I] Latency: min = 2.10 ms, max = 3.50 ms, mean = 2.42 ms, median = 2.38 ms, percentile(95%) = 2.81 ms
[12/01/2026-13:30:00] [I] Enqueue Time: min = 1.80 ms, max = 2.10 ms, mean = 1.90 ms, median = 1.89 ms, percentile(95%) = 1.96 ms
[12/01/2026-13:30:00] [I] H2D Latency: min = 0 ms, max = 0 ms, mean = 0 ms, median = 0 ms, percentile(95%) = 0 ms
[12/01/2026-13:30:00] [I] GPU Compute Time: min = 2.00 ms, max = 3.30 ms, mean = 2.30 ms, median = 2.26 ms, percentile(95%) = 2.65 ms
[12/01/2026-13:30:00] [I] D2H Latency: min = 0 ms, max = 0 ms, mean = 0 ms, median = 0 ms, percentile(95%) = 0 ms
[12/01/2026-13:30:00] [I] Total Host Walltime: 1.059 s
[12/01/2026-13:30:00] [I] Total GPU Compute Time: 1.059 s
"""
    parsed = parse_trtexec_output(sample_log)
    assert parsed["throughput_qps"] == 412.55, parsed
    assert parsed["latency_mean_ms"] == 2.42, parsed
    assert parsed["latency_p95_ms"] == 2.81, parsed
    assert parsed["enqueue_mean_ms"] == 1.90, parsed
    assert parsed["gpu_compute_mean_ms"] == 2.30, parsed
    assert parsed["gpu_compute_median_ms"] == 2.26, parsed
    assert parsed["gpu_compute_p95_ms"] == 2.65, parsed
    assert parsed["gpu_fps"] == round(1000.0 / 2.30, 2), parsed

    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(
            {
                "Layers": [
                    {"Name": "conv0", "LayerType": "CaskConvolution", "Precision": "INT8"},
                    {"Name": "Reformatting CopyNode", "LayerType": "Reformat", "Precision": "FP16"},
                    {"Name": "conv1", "LayerType": "CaskConvolution", "Precision": "FP16"},
                ]
            },
            tf,
        )
        tmp_path = tf.name
    try:
        linfo = parse_layer_info(tmp_path)
        assert linfo == {"total_layers": 3, "reformat_layers": 1, "int8_layers": 1}, linfo
    finally:
        os.remove(tmp_path)
    print("SELF_TEST_OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trt-root", default=os.path.expanduser("~/jetson_bench/trt_root"))
    parser.add_argument("--onnx-dir", default=os.path.expanduser("~/jetson_bench/onnx"))
    parser.add_argument("--engine-dir", default=os.path.expanduser("~/jetson_bench/engines"))
    parser.add_argument("--log-dir", default=os.path.expanduser("~/jetson_bench/logs"))
    parser.add_argument("--out-json", default=os.path.expanduser("~/jetson_bench/jetson_agx_orin_bench.json"))
    parser.add_argument("--warm-up-ms", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--workspace-mb", type=int, default=2048)
    parser.add_argument("--timing-cache", default=os.path.expanduser("~/jetson_bench/trt_timing.cache"))
    parser.add_argument("--avg-timing", type=int, default=2)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    trt_root = os.path.abspath(args.trt_root)
    trtexec_bin = os.path.join(trt_root, "usr", "src", "tensorrt", "bin", "trtexec")
    if not os.path.exists(trtexec_bin):
        raise FileNotFoundError(f"trtexec not found at {trtexec_bin}")

    env = os.environ.copy()
    ld_parts = [
        os.path.join(trt_root, "usr", "lib", "aarch64-linux-gnu"),
        os.path.join(trt_root, "usr", "local", "cuda-11.4", "targets", "aarch64-linux", "lib"),
        "/usr/lib/aarch64-linux-gnu/tegra",
    ]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    os.makedirs(args.engine_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)

    payload = get_system_metadata(trtexec_bin, env)
    payload["models"] = {}
    if os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            old = json.load(f)
        payload["models"] = old.get("models", {})

    targets = [m for m in MODELS if (args.only is None or m[0] in args.only)]
    for idx, (label, stage, onnx_name, is_qdq) in enumerate(targets, 1):
        if (not args.force) and label in payload["models"] and payload["models"][label].get("status") == "ok":
            print(f"[{idx}/{len(targets)}] SKIP already completed: {label}", flush=True)
            continue

        onnx_path = os.path.join(args.onnx_dir, onnx_name)
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Missing ONNX for {label}: {onnx_path}")

        engine_path = os.path.join(args.engine_dir, f"{label}.engine")
        layer_json = os.path.join(args.log_dir, f"{label}_layers.json")

        compile_s = None
        if args.force or (not os.path.exists(engine_path)) or (not os.path.exists(layer_json)):
            print(f"[{idx}/{len(targets)}] BUILD {label} ({onnx_name}, qdq={is_qdq})...", flush=True)
            build_cmd = [
                trtexec_bin,
                f"--onnx={onnx_path}",
                f"--saveEngine={engine_path}",
                "--fp16",
                f"--memPoolSize=workspace:{args.workspace_mb}",
                f"--avgTiming={args.avg_timing}",
                f"--timingCacheFile={args.timing_cache}",
                "--profilingVerbosity=detailed",
                f"--exportLayerInfo={layer_json}",
                "--buildOnly",
            ]
            if is_qdq:
                build_cmd.append("--int8")
            t0 = time.perf_counter()
            run_cmd(build_cmd, env, os.path.join(args.log_dir, f"{label}_build.log"))
            compile_s = round(time.perf_counter() - t0, 2)

        engine_mb = round(os.path.getsize(engine_path) / 1048576.0, 2)
        layer_info = parse_layer_info(layer_json)

        print(f"[{idx}/{len(targets)}] BENCH normal {label}...", flush=True)
        normal_out = run_cmd(
            [
                trtexec_bin,
                f"--loadEngine={engine_path}",
                f"--warmUp={args.warm_up_ms}",
                f"--iterations={args.iterations}",
                "--duration=0",
                "--noDataTransfers",
                "--streams=1",
                "--percentile=95",
            ],
            env,
            os.path.join(args.log_dir, f"{label}_normal.log"),
        )
        normal_stats = parse_trtexec_output(normal_out)

        print(f"[{idx}/{len(targets)}] BENCH cudagraph {label}...", flush=True)
        graph_out = run_cmd(
            [
                trtexec_bin,
                f"--loadEngine={engine_path}",
                f"--warmUp={args.warm_up_ms}",
                f"--iterations={args.iterations}",
                "--duration=0",
                "--noDataTransfers",
                "--useCudaGraph",
                "--streams=1",
                "--percentile=95",
            ],
            env,
            os.path.join(args.log_dir, f"{label}_graph.log"),
        )
        graph_stats = parse_trtexec_output(graph_out)

        payload["models"][label] = {
            "status": "ok",
            "stage": stage,
            "onnx": onnx_name,
            "is_qdq": is_qdq,
            "compile_s": compile_s,
            "engine_mb": engine_mb,
            "trt_profile": layer_info,
            "normal_b1": normal_stats,
            "cuda_graph_b1": graph_stats,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        n_ms = normal_stats.get("gpu_compute_mean_ms")
        g_ms = graph_stats.get("gpu_compute_mean_ms")
        print(
            f"   -> layers={layer_info['total_layers']} (int8={layer_info['int8_layers']}, refmt={layer_info['reformat_layers']}) | "
            f"{engine_mb} MB | normal={n_ms} ms | graph={g_ms} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
