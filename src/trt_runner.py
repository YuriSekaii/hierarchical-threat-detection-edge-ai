"""
src/trt_runner.py

Minimal direct TensorRT execution runner with CUDA Graph capture.
Bypasses Ultralytics AutoBackend per-call overhead and eliminates per-layer CPU
kernel-launch overhead (WDDM / ARM enqueue floor) on static-shape B=1 engines.
"""

import json
import os
import sys
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    import tensorrt as trt
except ImportError:
    trt = None

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from src.gpu_preprocess import letterbox_bgr_to_tensor

_INV_255 = 1.0 / 255.0


def _ensure_trt():
    global trt
    if trt is None:
        from src.engine_builder import ensure_tensorrt
        trt = ensure_tensorrt()
    return trt


def _trt_to_torch_dtype(trt_dt) -> torch.dtype:
    t = _ensure_trt()
    if trt_dt == t.DataType.HALF:
        return torch.float16
    if trt_dt == t.DataType.INT32:
        return torch.int32
    if trt_dt == t.DataType.INT8:
        return torch.int8
    if trt_dt == t.DataType.BOOL:
        return torch.bool
    return torch.float32


def load_engine_and_metadata(engine_path: str) -> Tuple[object, Dict]:
    """Deserializes a TensorRT engine, stripping Ultralytics' optional 4-byte JSON header."""
    t = _ensure_trt()
    meta: Dict = {}
    with open(engine_path, "rb") as f:
        raw_head = f.read(4)
        if len(raw_head) == 4:
            meta_len = int.from_bytes(raw_head, byteorder="little", signed=True)
            if 0 < meta_len < 1_000_000:
                try:
                    parsed = json.loads(f.read(meta_len).decode("utf-8"))
                    if isinstance(parsed, dict):
                        meta = parsed
                    else:
                        f.seek(0)
                except Exception:
                    f.seek(0)
            else:
                f.seek(0)
        else:
            f.seek(0)
        engine_bytes = f.read()

    runtime = t.Runtime(t.Logger(t.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    return engine, meta


def cpu_letterbox_bgr(frame_bgr: np.ndarray, dst_h: int, dst_w: int) -> Tuple[np.ndarray, float, int, int]:
    """Exact Ultralytics LetterBox(auto=False) on CPU returning contiguous RGB CHW uint8."""
    h, w = frame_bgr.shape[:2]
    r = min(dst_h / float(h), dst_w / float(w))
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (dst_w - new_w) / 2.0, (dst_h - new_h) / 2.0
    if (w, h) != (new_w, new_h):
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = frame_bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    bordered = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    chw = np.ascontiguousarray(bordered[:, :, ::-1].transpose(2, 0, 1))
    return chw, r, left, top


class TRTCudaGraphRunner:
    """
    Static-buffer TensorRT runner with automatic CUDA Graph capture and safe fallback.
    """

    def __init__(
        self,
        engine_path: str,
        device: str = "cuda:0",
        use_cuda_graph: bool = True,
        input_name: Optional[str] = None,
    ):
        t = _ensure_trt()
        self.engine_path = engine_path
        self.device = torch.device(device)
        with torch.cuda.device(self.device):
            self.engine, self.metadata = load_engine_and_metadata(engine_path)
            if self.engine is None:
                raise RuntimeError(f"[TRT] Failed to deserialize engine: {engine_path}")

            self.context = self.engine.create_execution_context()
            self.stream = torch.cuda.Stream(device=self.device)
            self.inputs: Dict[str, torch.Tensor] = {}
            self.outputs: Dict[str, torch.Tensor] = {}

            static_ok = True
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.engine.get_tensor_shape(name))
                if any(d <= 0 for d in shape):
                    static_ok = False
                    raise RuntimeError(
                        f"[TRT] Dynamic tensor shape {shape} on {name} in {os.path.basename(engine_path)} is not supported by TRTCudaGraphRunner"
                    )
                dt = _trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
                buf = torch.zeros(shape, device=self.device, dtype=dt)
                self.context.set_tensor_address(name, int(buf.data_ptr()))
                if self.engine.get_tensor_mode(name) == t.TensorIOMode.INPUT:
                    self.inputs[name] = buf
                else:
                    self.outputs[name] = buf

            if input_name is not None:
                if input_name not in self.inputs:
                    raise KeyError(f"[TRT] Input tensor '{input_name}' not found in {list(self.inputs.keys())}")
                self.input_name = input_name
            else:
                self.input_name = next(iter(self.inputs))
            self.input_buf = self.inputs[self.input_name]
            self.input_shape = tuple(self.input_buf.shape)

            # Staging buffers for 4D image engines (1, 3, H, W)
            self._pinned_u8: Optional[torch.Tensor] = None
            self._gpu_u8: Optional[torch.Tensor] = None
            if len(self.input_shape) == 4 and self.input_shape[0] == 1 and self.input_shape[1] == 3:
                self._pinned_u8 = torch.empty(self.input_shape, dtype=torch.uint8, pin_memory=True)
                self._gpu_u8 = torch.empty(self.input_shape, device=self.device, dtype=torch.uint8)

            self.graph: Optional[torch.cuda.CUDAGraph] = None
            self.cuda_graph_active = False
            if use_cuda_graph and static_ok:
                try:
                    self._capture_graph()
                    self.cuda_graph_active = True
                except Exception as e:
                    print(f"[TRT WARNING] CUDA Graph capture failed for {os.path.basename(engine_path)} ({e}); using execute_async_v3.")
                    self.graph = None
                    self.cuda_graph_active = False

    def _capture_graph(self) -> None:
        with torch.cuda.stream(self.stream):
            for _ in range(5):
                if not self.context.execute_async_v3(self.stream.cuda_stream):
                    raise RuntimeError("TRT warmup before CUDA Graph capture failed")
        self.stream.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=self.stream):
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TRT execute_async_v3 inside CUDA Graph capture failed")
        self.stream.synchronize()
        self.graph = g

    def _launch_on_stream(self) -> None:
        with torch.cuda.device(self.device):
            if self.graph is not None:
                with torch.cuda.stream(self.stream):
                    self.graph.replay()
            else:
                if not self.context.execute_async_v3(self.stream.cuda_stream):
                    raise RuntimeError(f"[TRT] execute_async_v3 failed for {os.path.basename(self.engine_path)}")

    def run_bgr(
        self,
        frame_bgr: np.ndarray,
        gpu_preprocess: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Tuple[float, float, float, int, int]]:
        """
        Preprocesses a BGR HWC uint8 frame into static input buffer and executes the engine.
        Returns (outputs_dict, (scale_r, pad_x, pad_y, orig_h, orig_w)).
        """
        orig_h, orig_w = frame_bgr.shape[:2]
        dst_h, dst_w = self.input_shape[2], self.input_shape[3]

        if gpu_preprocess:
            with torch.cuda.stream(self.stream):
                inp, meta = letterbox_bgr_to_tensor(frame_bgr, imgsz=(dst_h, dst_w), device=str(self.device))
                self.input_buf.copy_(inp.to(self.input_buf.dtype))
            scale_r, pad_x, pad_y = meta["r"], meta["pad_x"], meta["pad_y"]
        else:
            chw, scale_r, pad_x, pad_y = cpu_letterbox_bgr(frame_bgr, dst_h, dst_w)
            self._pinned_u8[0].copy_(torch.from_numpy(chw))
            with torch.cuda.stream(self.stream):
                self._gpu_u8.copy_(self._pinned_u8, non_blocking=True)
                # Normalize in fp32 then cast to match Ultralytics' uint8 -> float32/255 -> fp16 path.
                self.input_buf.copy_(self._gpu_u8.float().mul_(_INV_255).to(self.input_buf.dtype))

        self._launch_on_stream()
        self.stream.synchronize()
        return self.outputs, (scale_r, float(pad_x), float(pad_y), orig_h, orig_w)

    def run_tensor(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Executes on a single B=1 tensor (copies into static input buffer and clones outputs)."""
        if x.device != self.device:
            x = x.to(self.device)
        if x.dtype != self.input_buf.dtype:
            x = x.to(self.input_buf.dtype)
        # Ensure producer ops on caller's current stream complete before copying on self.stream.
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.input_buf.copy_(x.contiguous())
        self._launch_on_stream()
        self.stream.synchronize()
        return {k: v.clone() for k, v in self.outputs.items()}


if __name__ == "__main__":
    # Self-check: verify 0.0 diff between execute_async_v3 and CUDAGraph on Stage 1 engine.
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    eng = os.path.join(repo, "weights", "stage1_yolo26n_kd26x_fp16.engine")
    if os.path.exists(eng) and torch.cuda.is_available():
        r_norm = TRTCudaGraphRunner(eng, use_cuda_graph=False)
        r_graph = TRTCudaGraphRunner(eng, use_cuda_graph=True)
        assert r_graph.cuda_graph_active, "Expected CUDA Graph capture to succeed"
        torch.manual_seed(0)
        x = torch.rand(r_norm.input_shape, device="cuda:0", dtype=r_norm.input_buf.dtype)
        o1 = r_norm.run_tensor(x)["output0"].float()
        o2 = r_graph.run_tensor(x)["output0"].float()
        diff = float((o1 - o2).abs().max().item())
        assert diff == 0.0, f"Parity mismatch: {diff}"
        print(f"TRTCudaGraphRunner self-check OK (max_abs_diff={diff})")
    else:
        print("TRTCudaGraphRunner self-check skipped (no CUDA or engine missing)")
