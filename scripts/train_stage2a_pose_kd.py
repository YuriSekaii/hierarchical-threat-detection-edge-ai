"""
scripts/train_stage2a_pose_kd.py

Stage 2a Pose Knowledge Distillation & INT8 QAD Trainer.
Trains a pruned FP32/FP16 student (--no-quant) or calibrated INT8 PTQ student
against the frozen unfused YOLO26s-Pose teacher using:
  - Direct one2one (and one2many when unfused) Pose KD: cls + bbox + kpt (x,y) + kpt visibility
  - CrossKD: student neck features through frozen teacher one2one head
  - Neck feature MSE (P3, P4, P5)

Zero leakage: trains ONLY on lab_gt_clean/train.txt + cached frames from
data/{Cut-Down, Stab, Thrust, False Detected Clip}. Hard-blocks Ground_Truth,
Validate, and 2026-10-31 / Take 002.
"""

import argparse
import copy
import glob
import math
import os
import random
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import onnx
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.torch_utils import ModelEMA

import modelopt.onnx.autocast as moa
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.nn import TensorQuantizer

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from scripts.quantize_stage1_ptq import (
    build_entropy_int8_config,
    inspect_engine_layers,
    inspect_onnx_qdq,
    lock_sensitive_layers_fp16,
    patch_residual_add_quantizers,
)
from src.engine_builder import build_engine_from_onnx

DATA_DIR = os.path.join(REPO_DIR, "data", "stage1_negatives", "lab_gt_clean")
TRAIN_TXT = os.path.join(DATA_DIR, "train.txt")
VAL_TXT = os.path.join(DATA_DIR, "val.txt")
ACTION_TRAIN_DIRS = ["Cut-Down", "Stab", "Thrust", "False Detected Clip"]
FRAME_CACHE_DIR = os.path.join(REPO_DIR, "results", "amp_edge_speed", "stage2a_train_frames")


def _assert_no_leakage(path: str):
    norm = path.replace("\\", "/").lower()
    for forbidden in ("ground_truth", "002_checkerboard", "2026-10-31", "/validate/"):
        assert forbidden not in norm, f"Forbidden holdout/test path in Stage 2a training: {path}"


def _load_guarded_paths(txt_path: str):
    with open(txt_path, "r", encoding="utf-8") as f:
        paths = [l.strip() for l in f if l.strip()]
    for p in paths:
        _assert_no_leakage(p)
    return paths


def extract_or_load_action_frames(frames_per_video: int = 20):
    """Extract up to `frames_per_video` evenly spaced frames from Stage 2 training-only videos."""
    os.makedirs(FRAME_CACHE_DIR, exist_ok=True)
    cached = sorted(glob.glob(os.path.join(FRAME_CACHE_DIR, "*.jpg")))
    if len(cached) >= 500:
        return cached

    extracted = []
    for folder in ACTION_TRAIN_DIRS:
        vdir = os.path.join(REPO_DIR, "data", folder)
        vids = sorted(
            glob.glob(os.path.join(vdir, "**", "*.mp4"), recursive=True)
            + glob.glob(os.path.join(vdir, "**", "*.avi"), recursive=True)
        )
        for vp in vids:
            _assert_no_leakage(vp)
            cap = cv2.VideoCapture(vp)
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n_frames <= 0:
                cap.release()
                continue
            indices = np.linspace(0, n_frames - 1, min(frames_per_video, n_frames), dtype=int)
            stem = f"{folder.replace(' ', '_')}_{os.path.splitext(os.path.basename(vp))[0]}"
            for idx in indices:
                out_p = os.path.join(FRAME_CACHE_DIR, f"{stem}_f{idx:05d}.jpg")
                if not os.path.exists(out_p):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    cv2.imwrite(out_p, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                extracted.append(out_p)
            cap.release()
    return sorted(glob.glob(os.path.join(FRAME_CACHE_DIR, "*.jpg")))


class PoseKDImageDataset(Dataset):
    """Loads images at exact (384, 640) letterbox with online tensor-aligned augmentations."""

    def __init__(self, img_paths, imgsz=(384, 640), augment: bool = False):
        self.paths = img_paths
        self.imgsz = imgsz
        self.augment = augment
        self.lb = LetterBox(imgsz, auto=False, stride=32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        if img is None:
            img = np.zeros((self.imgsz[0], self.imgsz[1], 3), dtype=np.uint8)
        img_lb = self.lb(image=img)

        if self.augment:
            if random.random() < 0.5:
                img_lb = img_lb[:, ::-1].copy()
            if random.random() < 0.5:
                alpha = random.uniform(0.82, 1.18)
                beta = random.uniform(-14.0, 14.0)
                img_lb = np.clip(img_lb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.3:
                hsv = cv2.cvtColor(img_lb, cv2.COLOR_BGR2HSV).astype(np.int16)
                hsv[..., 1] = np.clip(hsv[..., 1] + random.randint(-20, 20), 0, 255)
                img_lb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        x = img_lb[..., ::-1].transpose((2, 0, 1))
        x = np.ascontiguousarray(x)
        return torch.from_numpy(x).float() / 255.0


def _attach_neck_hooks(model):
    feats = {}
    handles = [
        model.model[idx].register_forward_hook(lambda _m, _i, out, k=idx: feats.__setitem__(k, out))
        for idx in (16, 19, 22)
    ]
    return feats, handles


def _pose_head_kd_loss(s_out: dict, t_out: dict) -> tuple[torch.Tensor, dict]:
    """Distill Pose26 head outputs (scores, boxes, 17 keypoints x/y + vis, sigma)."""
    t_prob = t_out["scores"].sigmoid().detach()  # (B, 1, N)
    w_cls = 1.0 + 4.0 * t_prob
    loss_cls = (F.binary_cross_entropy_with_logits(s_out["scores"], t_prob, reduction="none") * w_cls).mean()

    w = ((t_prob > 0.10).float() * t_prob + 0.05 * t_prob).detach()
    w_norm = w.sum().clamp_min(1.0)

    loss_box = (F.smooth_l1_loss(s_out["boxes"], t_out["boxes"].detach(), reduction="none") * w).sum() / (w_norm * 4.0)

    b, _, n = s_out["kpts"].shape
    s_kp = s_out["kpts"].view(b, 17, 3, n)
    t_kp = t_out["kpts"].detach().view(b, 17, 3, n)
    loss_kpt_xy = (F.smooth_l1_loss(s_kp[:, :, :2, :], t_kp[:, :, :2, :], beta=0.5, reduction="none") * w.unsqueeze(2)).sum() / (w_norm * 34.0)
    loss_kpt_vis = (F.binary_cross_entropy_with_logits(s_kp[:, :, 2, :], t_kp[:, :, 2, :].sigmoid(), reduction="none") * w).sum() / (w_norm * 17.0)

    loss_sig = torch.tensor(0.0, device=loss_cls.device)
    if "kpts_sigma" in s_out and "kpts_sigma" in t_out:
        loss_sig = (F.smooth_l1_loss(s_out["kpts_sigma"], t_out["kpts_sigma"].detach(), reduction="none") * w).sum() / (w_norm * 34.0)

    total = loss_cls + 2.0 * loss_box + 5.0 * loss_kpt_xy + 1.0 * loss_kpt_vis + 0.5 * loss_sig
    return total, {
        "cls": float(loss_cls.item()),
        "box": float(loss_box.item()),
        "kpt_xy": float(loss_kpt_xy.item()),
        "kpt_vis": float(loss_kpt_vis.item()),
    }


def _box_iou_single(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


@torch.no_grad()
def evaluate_pose_val(student_eval, teacher, val_loader, device):
    """Compare decoded (1, 300, 57) student vs teacher detections on val.txt."""
    student_eval.eval()
    teacher.eval()
    for m in (student_eval, teacher):
        m.end2end = True
        h = m.model[-1]
        h.export = True
        h.format = "onnx"
        h.end2end = True
        h.max_det = 300
        h.shape = None

    n_teacher, n_matched = 0, 0
    ious, kpt_l2s = [], []

    for imgs in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        t_out = teacher(imgs).cpu().numpy()  # (B, 300, 57)
        s_out = student_eval(imgs).cpu().numpy()
        for bi in range(t_out.shape[0]):
            t_rows = t_out[bi][t_out[bi, :, 4] >= 0.25]
            s_rows = s_out[bi][s_out[bi, :, 4] >= 0.25]
            n_teacher += len(t_rows)
            for tr in t_rows:
                tb = tr[:4]
                tk = tr[6:].reshape(17, 3)[:, :2]
                best_iou, best_sr = 0.0, None
                for sr in s_rows:
                    iou = _box_iou_single(tb, sr[:4])
                    if iou > best_iou:
                        best_iou, best_sr = iou, sr
                if best_sr is not None and best_iou >= 0.30:
                    n_matched += 1
                    ious.append(best_iou)
                    sk = best_sr[6:].reshape(17, 3)[:, :2]
                    kpt_l2s.extend(np.linalg.norm(sk - tk, axis=-1).tolist())

    for m in (student_eval, teacher):
        h = m.model[-1]
        h.export = False
        h.shape = None

    det_recall = n_matched / max(n_teacher, 1)
    med_iou = float(np.median(ious)) if ious else 0.0
    med_kpt = float(np.median(kpt_l2s)) if kpt_l2s else 999.0
    p95_kpt = float(np.percentile(kpt_l2s, 95)) if kpt_l2s else 999.0
    score = med_kpt + 20.0 * (1.0 - med_iou) + (100.0 if det_recall < 0.98 else 0.0)
    return {
        "det_recall": det_recall,
        "med_iou": med_iou,
        "med_kpt_px": med_kpt,
        "p95_kpt_px": p95_kpt,
        "score": score,
    }


def export_pose_to_tensorrt(student, out_stem: str, quantized: bool):
    weights_dir = os.path.join(REPO_DIR, "weights")
    fp32_onnx = os.path.join(weights_dir, f"{out_stem}_fp32.onnx")
    fp16_onnx = os.path.join(weights_dir, f"{out_stem}_fp16.onnx")
    engine_path = os.path.join(weights_dir, f"{out_stem}.engine")

    m = copy.deepcopy(student).cpu().float().eval()
    m.end2end = True
    head = m.model[-1]
    head.export = True
    head.format = "onnx"
    head.end2end = True
    head.max_det = 300
    head.shape = None

    dummy = torch.zeros(1, 3, 384, 640, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        out = m(dummy)
        assert tuple(out.shape) == (1, 300, 57), f"Unexpected Pose26 export shape: {out.shape}"
        torch.onnx.export(
            m, dummy, fp32_onnx, opset_version=17,
            input_names=["images"], output_names=["output0"],
            do_constant_folding=True,
        )
    if quantized:
        inspect_onnx_qdq(fp32_onnx)

    print(f"[AUTOCAST] {os.path.basename(fp32_onnx)} -> {os.path.basename(fp16_onnx)} (fp16, data_max=2048)...", flush=True)
    mp = moa.convert_to_mixed_precision(
        onnx_path=fp32_onnx,
        low_precision_type="fp16",
        data_max=2048,
        keep_io_types=False,
        providers=["cpu"],
    )
    onnx.save(mp, fp16_onnx)
    if quantized:
        inspect_onnx_qdq(fp16_onnx)

    metadata = {
        "description": f"Stage 2a Pose ({out_stem})",
        "author": "Ultralytics",
        "version": "8.4.9",
        "stride": 32,
        "task": "pose",
        "batch": 1,
        "imgsz": [384, 640],
        "names": {0: "person"},
        "kpt_shape": [17, 3],
        "end2end": True,
    }
    build_engine_from_onnx(onnx_path=fp16_onnx, engine_path=engine_path, metadata=metadata, workspace_gb=1.0)
    profile = inspect_engine_layers(engine_path)
    return engine_path, profile


def build_student_and_teacher(args, device):
    teacher_yolo = YOLO(args.teacher_pt, task="pose")
    teacher = teacher_yolo.model.to(device).eval()
    teacher.end2end = True
    for p in teacher.parameters():
        p.requires_grad = False

    if args.no_quant:
        ckpt = torch.load(args.student_pt, map_location=device, weights_only=False)
        student = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else YOLO(args.student_pt, task="pose").model
        student = student.to(device).float()
        student.end2end = True
    else:
        ckpt = torch.load(args.student_pt, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt and "train_args" not in ckpt:
            student = ckpt["model"].to(device).float().eval()
        else:
            student = YOLO(args.student_pt, task="pose").model.to(device).eval()
        student.fuse()
        student.end2end = True
        mtq.quantize(student, build_entropy_int8_config(), forward_loop=None)
        patch_residual_add_quantizers(student)
        sd = torch.load(args.calib_ckpt, map_location=device, weights_only=False)
        for name, mod in student.named_modules():
            if isinstance(mod, TensorQuantizer):
                k = f"{name}._amax"
                if k in sd:
                    mod.amax = sd[k].clone().detach().to(device)
                    mod.enable_quant()
                    mod.disable_calib()
        student.load_state_dict(sd, strict=False)
        student.to(device)
        lock_sensitive_layers_fp16(student, lock_p3=False)

    for p in student.parameters():
        p.requires_grad = True
    student.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, epochs=args.epochs)
    return student, teacher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-pt", type=str, default=os.path.join(REPO_DIR, "weights", "yolo26s-pose.pt"))
    parser.add_argument("--student-pt", type=str, default=os.path.join(REPO_DIR, "weights", "yolo26s-pose.pt"))
    parser.add_argument("--calib-ckpt", type=str, default=os.path.join(REPO_DIR, "weights", "yolo26s-pose_int8ptq_calib.pt"))
    parser.add_argument("--out-stem", type=str, default="yolo26s-pose_int8qad")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kd-weight", type=float, default=1.0)
    parser.add_argument("--cross-weight", type=float, default=1.0)
    parser.add_argument("--feat-weight", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--no-quant", action="store_true")
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args()

    device = args.device
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    lab_train = _load_guarded_paths(TRAIN_TXT)
    act_frames = extract_or_load_action_frames(frames_per_video=20)
    train_paths = lab_train + act_frames
    val_paths = _load_guarded_paths(VAL_TXT)
    print(f"[DATA] Train={len(train_paths)} ({len(lab_train)} lab + {len(act_frames)} action frames), Val={len(val_paths)}", flush=True)

    train_ds = PoseKDImageDataset(train_paths, imgsz=(384, 640), augment=True)
    val_ds = PoseKDImageDataset(val_paths, imgsz=(384, 640), augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    student, teacher = build_student_and_teacher(args, device)
    ema = ModelEMA(student) if args.ema else None  # before forward hooks

    s_feats_dict, s_handles = _attach_neck_hooks(student)
    t_feats_dict, t_handles = _attach_neck_hooks(teacher)
    s_head = student.model[-1]
    t_head = teacher.model[-1]
    has_o2m = bool(s_head.one2many.get("box_head")) and bool(t_head.one2many.get("box_head"))

    with torch.no_grad():
        dummy_probe = torch.zeros(1, 3, 384, 640, device=device)
        student.eval()
        teacher.eval()
        _ = student(dummy_probe)
        _ = teacher(dummy_probe)
        s_chs = [int(s_feats_dict[k].shape[1]) for k in (16, 19, 22)]
        t_chs = [int(t_feats_dict[k].shape[1]) for k in (16, 19, 22)]
        s_feats_dict.clear()
        t_feats_dict.clear()

    adapters = (
        torch.nn.ModuleList([torch.nn.Conv2d(sc, tc, 1, bias=False) for sc, tc in zip(s_chs, t_chs)]).to(device)
        if s_chs != t_chs
        else None
    )
    print(
        f"[INIT] out_stem={args.out_stem}, no_quant={args.no_quant}, has_o2m={has_o2m}, ema={args.ema}, "
        f"s_chs={s_chs}, t_chs={t_chs}, use_adapters={adapters is not None}",
        flush=True,
    )

    student_params = [p for p in student.parameters() if p.requires_grad]
    param_groups = [{"params": student_params, "lr": args.lr}]
    all_params = list(student_params)
    if adapters is not None:
        ad_params = list(adapters.parameters())
        param_groups.append({"params": ad_params, "lr": max(args.lr, 1e-3)})
        all_params.extend(ad_params)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = len(train_loader) * args.warmup_epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda st: (
            (st + 1) / max(warmup_steps, 1)
            if st < warmup_steps
            else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup_steps) / max(total_steps - warmup_steps, 1)))
        ),
    )

    weights_dir = os.path.join(REPO_DIR, "weights")
    best_ckpt = os.path.join(weights_dir, f"{args.out_stem}_best.pt")
    best_score = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        student.train()
        if not has_o2m:
            s_head.eval()  # fused Pose26 strips kpts_sigma_head
        s_head.export = False
        losses = []

        for step, imgs in enumerate(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            s_feats_dict.clear()
            t_feats_dict.clear()

            with torch.no_grad():
                _ = teacher(imgs)
                t_feats = [t_feats_dict[k].detach() for k in (16, 19, 22)]
                t_o2o = t_head.forward_head(t_feats, **t_head.one2one)
                t_o2m = t_head.forward_head(t_feats, **t_head.one2many) if has_o2m else None

            _ = student(imgs)
            s_feats = [s_feats_dict[k] for k in (16, 19, 22)]  # non-detached!
            s_o2o = s_head.forward_head(s_feats, **s_head.one2one)

            loss_kd, parts = _pose_head_kd_loss(s_o2o, t_o2o)
            if has_o2m:
                s_o2m = s_head.forward_head(s_feats, **s_head.one2many)
                loss_o2m, _ = _pose_head_kd_loss(s_o2m, t_o2m)
                loss_kd = loss_kd + 0.5 * loss_o2m

            adapted_s_feats = [ad(sf) for ad, sf in zip(adapters, s_feats)] if adapters is not None else s_feats
            c_o2o = t_head.forward_head(adapted_s_feats, **t_head.one2one)
            loss_cross, _ = _pose_head_kd_loss(c_o2o, t_o2o)
            loss_feat = sum(F.mse_loss(asf, tf) for asf, tf in zip(adapted_s_feats, t_feats)) / len(t_feats)

            loss = args.kd_weight * loss_kd + args.cross_weight * loss_cross + args.feat_weight * loss_feat
            assert torch.isfinite(loss), f"Non-finite loss at epoch {epoch} step {step}: {loss}"

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=10.0)
            if args.sanity_check and step == 0:
                bb_grad = sum(float(p.grad.abs().mean()) for n, p in student.named_parameters() if "model.2." in n and p.grad is not None)
                hd_grad = sum(float(p.grad.abs().mean()) for n, p in student.named_parameters() if "model.23." in n and p.grad is not None)
                print(f"[SANITY] step=0 loss={loss.item():.4f} parts={parts} bb_grad={bb_grad:.6f} hd_grad={hd_grad:.6f}", flush=True)
                assert bb_grad > 0.0 and hd_grad > 0.0, "Zero gradient detected in backbone or head!"

            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(student)
            losses.append(float(loss.item()))

            if args.sanity_check and step >= 1:
                break

        eval_model = ema.ema if ema is not None else student
        val_metrics = evaluate_pose_val(eval_model, teacher, val_loader, device)
        dt = time.time() - t0
        print(
            f"[Ep {epoch:02d}/{args.epochs}] loss={np.mean(losses):.4f} "
            f"val_detR={val_metrics['det_recall']*100:.2f}% iou={val_metrics['med_iou']:.4f} "
            f"kpt_med={val_metrics['med_kpt_px']:.2f}px p95={val_metrics['p95_kpt_px']:.2f}px "
            f"score={val_metrics['score']:.2f} ({dt:.1f}s)",
            flush=True,
        )

        if val_metrics["score"] < best_score:
            best_score = val_metrics["score"]
            if args.no_quant:
                save_m = copy.deepcopy(eval_model).cpu()
                for mod in save_m.modules():
                    mod._forward_hooks.clear()
                torch.save(
                    {"model": save_m, "names": {0: "person"}, "val": val_metrics, "epoch": epoch},
                    best_ckpt,
                )
            else:
                torch.save(eval_model.state_dict(), best_ckpt)
            print(f"  -> Saved new best {os.path.basename(best_ckpt)} (score={best_score:.2f})", flush=True)

        if args.sanity_check:
            print("[SANITY CHECK] Passed 2 batches + val + checkpoint save.", flush=True)
            for h in s_handles + t_handles:
                h.remove()
            return

    for h in s_handles + t_handles:
        h.remove()

    if not args.skip_export:
        if args.no_quant:
            ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            best_model = ckpt["model"]
        else:
            best_model = ema.ema if ema is not None else student
            sd = torch.load(best_ckpt, map_location=device, weights_only=False)
            best_model.load_state_dict(sd, strict=False)
        eng_path, profile = export_pose_to_tensorrt(best_model, args.out_stem, quantized=not args.no_quant)
        print(f"[EXPORT DONE] {eng_path} -> {profile}", flush=True)


if __name__ == "__main__":
    main()
