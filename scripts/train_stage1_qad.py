"""
scripts/train_stage1_qad.py

Step 2b (and reusable for Step 3): Custom PyTorch QAD / CrossKD + OSA Distillation Trainer.
Never uses YOLO.train() (which strips ModelOpt quantizers).
Trains from a calibrated PTQ student (or pruned FP32 student with --no-quant) against the
frozen FP32 teacher using:
  - Supervised E2ELoss.one2one.loss (on live neck features)
  - Direct one2one distillation (BCE + teacher-weighted GIoU)
  - CrossKD (CVPR 2024): student neck features through frozen teacher one2one head (QFL + GIoU)
  - OSA (QATDet ISPRS 2026): inverse-area weighted neck feature MSE (cosine ramp-up)

Never trains or validates on Ground_Truth_Dataset or Take 002.
"""

import argparse
import copy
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
from torchvision.ops import nms as tv_nms
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import LetterBox
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.loss import E2ELoss
from ultralytics.utils.metrics import bbox_iou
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
from scripts.validate_stage1_ground_truth import calculate_iou, xywhn2xyxy
from src.engine_builder import build_engine_from_onnx

DATA_DIR = os.path.join(REPO_DIR, "data", "stage1_negatives", "lab_gt_clean")
TRAIN_TXT = os.path.join(DATA_DIR, "train.txt")
VAL_TXT = os.path.join(DATA_DIR, "val.txt")


def _load_guarded_paths(txt_path: str):
    with open(txt_path, "r", encoding="utf-8") as f:
        paths = [l.strip() for l in f if l.strip()]
    for p in paths:
        norm = p.replace("\\", "/").lower()
        assert "ground_truth" not in norm, f"Forbidden test path: {p}"
        assert "002_checkerboard" not in norm and "2026-10-31" not in norm, f"Forbidden Take 002 path: {p}"
    return paths


class Stage1LetterboxDataset(Dataset):
    """Loads Stage 1 images and transforms YOLO labels to exact (384, 640) letterbox coords."""

    def __init__(self, img_paths, imgsz=(384, 640), augment: bool = False):
        self.paths = img_paths
        self.imgsz = imgsz
        self.augment = augment
        self.lb = LetterBox(imgsz, auto=False, stride=32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = cv2.imread(p)
        if img is None:
            img = np.zeros((self.imgsz[0], self.imgsz[1], 3), dtype=np.uint8)
        oh, ow = img.shape[:2]
        th, tw = self.imgsz

        r = min(th / oh, tw / ow)
        nw, nh = round(ow * r), round(oh * r)
        left = round((tw - nw) / 2.0 - 0.1)
        top = round((th - nh) / 2.0 - 0.1)

        img_lb = self.lb(image=img)

        lbl_path = p.replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")
        lbl_path = os.path.splitext(lbl_path)[0] + ".txt"
        boxes = []
        if os.path.exists(lbl_path):
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = float(int(parts[0]))
                        cx, cy, bw, bh = map(float, parts[1:5])
                        cx_lb = np.clip((cx * ow * r + left) / tw, 0.0, 1.0)
                        cy_lb = np.clip((cy * oh * r + top) / th, 0.0, 1.0)
                        bw_lb = np.clip((bw * ow * r) / tw, 1e-4, 1.0)
                        bh_lb = np.clip((bh * oh * r) / th, 1e-4, 1.0)
                        boxes.append([cls, cx_lb, cy_lb, bw_lb, bh_lb])

        if self.augment:
            if random.random() < 0.5:
                img_lb = img_lb[:, ::-1].copy()
                for b in boxes:
                    b[1] = 1.0 - b[1]
            if random.random() < 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-12.0, 12.0)
                img_lb = np.clip(img_lb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        x = img_lb[..., ::-1].transpose((2, 0, 1))
        x = np.ascontiguousarray(x)
        tensor = torch.from_numpy(x).float() / 255.0
        lbl_arr = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 5), dtype=np.float32)
        return tensor, torch.from_numpy(lbl_arr)


def collate_yolo_batch(items):
    imgs = torch.stack([it[0] for it in items], dim=0)
    b_idx, cls_list, box_list = [], [], []
    for i, (_, lbl) in enumerate(items):
        if lbl.shape[0] > 0:
            b_idx.append(torch.full((lbl.shape[0],), i, dtype=torch.float32))
            cls_list.append(lbl[:, 0:1])
            box_list.append(lbl[:, 1:5])
    return {
        "img": imgs,
        "batch_idx": torch.cat(b_idx, dim=0) if b_idx else torch.zeros((0,), dtype=torch.float32),
        "cls": torch.cat(cls_list, dim=0) if cls_list else torch.zeros((0, 1), dtype=torch.float32),
        "bboxes": torch.cat(box_list, dim=0) if box_list else torch.zeros((0, 4), dtype=torch.float32),
    }


def _clean_copy_for_save(m):
    mc = copy.deepcopy(m).cpu()
    for sub in mc.modules():
        sub._forward_hooks.clear()
    return mc


def _attach_neck_hooks(nn_model, store: dict):
    neck_ids = tuple(int(i) for i in nn_model.model[-1].f)
    handles = []
    for idx in neck_ids:
        handles.append(
            nn_model.model[idx].register_forward_hook(lambda mod, inp, out, k=idx: store.__setitem__(k, out))
        )
    return handles, neck_ids


def _slice_pred_scales(pred: dict, n_anchors: int, n_scales: int) -> dict:
    if pred["scores"].shape[-1] == n_anchors:
        return pred
    return {
        "boxes": pred["boxes"][..., :n_anchors],
        "scores": pred["scores"][..., :n_anchors],
        "feats": pred["feats"][:n_scales],
    }


def compute_osa_loss(feats_s, feats_t, batch, device):
    """Object-Scale-Aware (QATDet ISPRS 2026) inverse-area weighted feature MSE."""
    B = feats_s[0].shape[0]
    b_idx = batch["batch_idx"].long().tolist()
    cls_l = batch["cls"].squeeze(-1).long().tolist() if batch["cls"].numel() else []
    boxes = batch["bboxes"].tolist() if batch["bboxes"].numel() else []

    total = torch.tensor(0.0, device=device)
    for fs, ft in zip(feats_s, feats_t):
        _, _, H, W = fs.shape
        w_map = torch.full((B, 1, H, W), 0.02, device=device, dtype=torch.float32)
        for bi, ci, (cx, cy, bw, bh) in zip(b_idx, cls_l, boxes):
            x1 = max(0, int(math.floor((cx - bw * 0.5) * W)))
            y1 = max(0, int(math.floor((cy - bh * 0.5) * H)))
            x2 = min(W, int(math.ceil((cx + bw * 0.5) * W)))
            y2 = min(H, int(math.ceil((cy + bh * 0.5) * H)))
            if x2 <= x1 or y2 <= y1:
                continue
            area = max(1.0, (bw * W) * (bh * H))
            val = min(2.0, (2.0 if ci == 1 else 1.0) / area)
            w_map[bi, 0, y1:y2, x1:x2] = torch.clamp(w_map[bi, 0, y1:y2, x1:x2], min=val)
        diff2 = (fs.float() - ft.detach().float()).pow(2)
        total = total + (w_map * diff2).sum() / (w_map.sum() * fs.shape[1]).clamp(min=1.0)
    return total / len(feats_s)


def compute_distill_pair(head_for_decode, pred_s, pred_t, qfl: bool = False):
    """Class + teacher-weighted GIoU distillation on one2one outputs."""
    t_prob = pred_t["scores"].float().sigmoid()
    s_logits = pred_s["scores"].float()
    norm = t_prob.sum().clamp(min=1.0)

    if qfl:
        s_prob = s_logits.sigmoid()
        focal_w = (t_prob - s_prob).abs().pow(2.0)
        bce = F.binary_cross_entropy_with_logits(s_logits, t_prob, reduction="none")
        loss_cls = (focal_w * bce).sum() / norm
    else:
        loss_cls = F.binary_cross_entropy_with_logits(s_logits, t_prob, reduction="sum") / norm

    dbox_s = head_for_decode._get_decode_boxes(pred_s).float().permute(0, 2, 1)  # (B, 5040, 4) xyxy/xywh
    with torch.no_grad():
        dbox_t = head_for_decode._get_decode_boxes(pred_t).float().permute(0, 2, 1)
    # Detect._get_decode_boxes uses decode_bboxes which returns xyxy when end2end=True? Check xywh=False/True:
    # Detect.decode_bboxes(distance, anchors) -> dist2bbox(..., xywh=True) by default in Detect; let's use xywh=True
    valid = (
        (dbox_s[..., 2] > dbox_s[..., 0])
        & (dbox_s[..., 3] > dbox_s[..., 1])
        & (dbox_t[..., 2] > dbox_t[..., 0])
        & (dbox_t[..., 3] > dbox_t[..., 1])
    )
    iou = bbox_iou(dbox_s, dbox_t, xywh=False, GIoU=True).squeeze(-1).clamp(-1.0, 1.0)
    giou_term = torch.where(valid, 1.0 - iou, torch.zeros_like(iou))
    l1_term = F.smooth_l1_loss(pred_s["boxes"].float(), pred_t["boxes"].float().detach(), reduction="none").mean(dim=1)
    w_obj = t_prob.amax(dim=1)  # (B, 5040)
    loss_box = ((giou_term + 0.5 * l1_term) * w_obj).sum() / w_obj.sum().clamp(min=1.0)
    return loss_cls, loss_box


@torch.no_grad()
def evaluate_val_knife(nn_model, val_loader, device, conf=0.20, iou_thresh=0.20):
    """Evaluate knife (class 1) P/R/F1 on lab_gt_clean/val.txt."""
    was_training = nn_model.training
    nn_model.eval()
    head = nn_model.model[-1]
    prev_export = head.export
    head.export = True
    head.end2end = True
    head.max_det = 300
    head.shape = None

    tp = fp = fn = 0
    for batch in val_loader:
        imgs = batch["img"].to(device, non_blocking=True)
        preds = nn_model(imgs)  # (B, 300, 6) in [x1, y1, x2, y2, score, cls] pixel coords
        B = imgs.shape[0]
        b_idx = batch["batch_idx"].long()
        cls_t = batch["cls"].squeeze(-1).long()
        boxes_t = batch["bboxes"]

        for i in range(B):
            gt_mask = (b_idx == i) & (cls_t == 1)
            gt_xyxy = [xywhn2xyxy(*boxes_t[j].tolist()) for j in torch.where(gt_mask)[0]]

            p = preds[i]
            keep_m = (p[:, 4] >= conf) & (p[:, 5].long() == 1)
            p_kept = p[keep_m]
            if p_kept.shape[0] > 1:
                idx_nms = tv_nms(p_kept[:, :4], p_kept[:, 4], 0.50)
                p_kept = p_kept[idx_nms]
            pred_norm = []
            for row in p_kept[:, :4].cpu().tolist():
                pred_norm.append([row[0] / 640.0, row[1] / 384.0, row[2] / 640.0, row[3] / 384.0])

            matched = set()
            for pb in pred_norm:
                best_iou, best_g = 0.0, -1
                for gi, gb in enumerate(gt_xyxy):
                    if gi in matched:
                        continue
                    v = calculate_iou(pb, gb)
                    if v > best_iou:
                        best_iou, best_g = v, gi
                if best_iou >= iou_thresh:
                    tp += 1
                    matched.add(best_g)
                else:
                    fp += 1
            fn += len(gt_xyxy) - len(matched)

    head.export = prev_export
    head.shape = None
    if was_training:
        nn_model.train()

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec * 100, 2), "recall": round(rec * 100, 2), "f1": round(f1 * 100, 2), "tp": tp, "fp": fp, "fn": fn}


def export_qad_to_trt(nn_model, out_stem: str, names: dict, quantized: bool = True, workspace_gb: float = 1.0):
    weights_dir = os.path.join(REPO_DIR, "weights")
    fp32_onnx = os.path.join(weights_dir, f"{out_stem}_fp32.onnx")
    fp16_onnx = os.path.join(weights_dir, f"{out_stem}_fp16.onnx")
    engine_path = os.path.join(weights_dir, f"{out_stem}.engine")

    nn_model.cpu().eval()
    if not quantized:
        nn_model.fuse()
    nn_model.end2end = True
    head = nn_model.model[-1]
    head.export = True
    head.format = "onnx"
    head.end2end = True
    head.max_det = 300
    head.shape = None

    dummy = torch.zeros(1, 3, 384, 640, device="cpu", dtype=torch.float32)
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
    if quantized:
        inspect_onnx_qdq(fp32_onnx)

    print(f"[AUTOCAST] Converting {os.path.basename(fp32_onnx)} -> {os.path.basename(fp16_onnx)} (fp16, data_max=2048)...")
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
        "description": f"Stage 1 ({out_stem})",
        "author": "Ultralytics",
        "version": "8.4.9",
        "stride": 32,
        "task": "detect",
        "batch": 1,
        "imgsz": [384, 640],
        "names": names,
        "end2end": True,
    }
    build_engine_from_onnx(onnx_path=fp16_onnx, engine_path=engine_path, metadata=metadata, workspace_gb=workspace_gb)
    profile = inspect_engine_layers(engine_path)
    return engine_path, profile


def build_student_and_teacher(args, device):
    teacher_yolo = YOLO(args.teacher_pt, task="detect")
    teacher = teacher_yolo.model.to(device).eval()
    teacher.end2end = True
    for p in teacher.parameters():
        p.requires_grad = False

    if not args.no_quant:
        if args.student_pt.endswith("_calib.pt") or args.student_pt == args.teacher_pt:
            student = YOLO(args.teacher_pt, task="detect").model.to(device).eval()
        else:
            ckpt = torch.load(args.student_pt, map_location=device, weights_only=False)
            if isinstance(ckpt, dict) and "model" in ckpt and "train_args" not in ckpt:
                student = ckpt["model"].to(device).float().eval()
            else:
                student = YOLO(args.student_pt, task="detect").model.to(device).eval()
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
    else:
        ckpt = torch.load(args.student_pt, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt and "train_args" not in ckpt:
            student = ckpt["model"].to(device).float()
        else:
            student = YOLO(args.student_pt, task="detect").model.to(device).float()
        student.end2end = True

    for p in student.parameters():
        p.requires_grad = True
    student.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, epochs=args.epochs)
    names = teacher_yolo.names if isinstance(teacher_yolo.names, dict) else dict(enumerate(teacher_yolo.names))
    return student, teacher, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-pt", type=str, default=os.path.join(REPO_DIR, "weights", "stage1_repro846_kdgtclean_p250.pt"))
    parser.add_argument("--student-pt", type=str, default=os.path.join(REPO_DIR, "weights", "stage1_repro846_kdgtclean_p250.pt"))
    parser.add_argument("--calib-ckpt", type=str, default=os.path.join(REPO_DIR, "weights", "stage1_repro846_kdgtclean_p250_int8ptq_calib.pt"))
    parser.add_argument("--out-stem", type=str, default="stage1_repro846_kdgtclean_p250_int8qad")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--osa-weight", type=float, default=0.5)
    parser.add_argument("--kd-weight", type=float, default=1.0)
    parser.add_argument("--cross-weight", type=float, default=0.5)
    parser.add_argument("--sup-weight", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--use-o2m", action="store_true")
    parser.add_argument("--no-quant", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--use-yolo-aug", action="store_true")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--save-metric", type=str, choices=["f1", "rf1"], default="f1")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--workspace-gb", type=float, default=1.0)
    args = parser.parse_args()

    device = args.device
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    train_paths = _load_guarded_paths(TRAIN_TXT)
    val_paths = _load_guarded_paths(VAL_TXT)
    if args.use_yolo_aug:
        hyp = get_cfg(overrides={"imgsz": args.imgsz, "mosaic": 1.0, "mixup": 0.1, "degrees": 15.0, "fliplr": 0.5})
        train_ds = YOLODataset(
            img_path=TRAIN_TXT,
            imgsz=args.imgsz,
            batch_size=args.batch_size,
            augment=True,
            hyp=hyp,
            rect=False,
            data={"names": {0: "hand_grip_knife", 1: "knife", 2: "phone"}},
        )
        for p in train_ds.im_files:
            norm = p.replace("\\", "/").lower()
            assert "ground_truth" not in norm, f"Forbidden test path: {p}"
            assert "002_checkerboard" not in norm and "2026-10-31" not in norm, f"Forbidden Take 002 path: {p}"
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(args.workers > 0),
            collate_fn=YOLODataset.collate_fn,
        )
    else:
        train_ds = Stage1LetterboxDataset(train_paths, augment=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(args.workers > 0),
            collate_fn=collate_yolo_batch,
        )
    val_ds = Stage1LetterboxDataset(val_paths, augment=False)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(args.workers > 0),
        collate_fn=collate_yolo_batch,
    )

    b0 = next(iter(train_loader))
    assert torch.isfinite(b0["img"].float()).all() and (b0["bboxes"].numel() == 0 or (b0["bboxes"].min() >= 0.0 and b0["bboxes"].max() <= 1.0))
    print(f"[DATA] train={len(train_ds)}, val={len(val_ds)}, yolo_aug={args.use_yolo_aug}, imgsz={args.imgsz}, b0_img={tuple(b0['img'].shape)}, b0_boxes={len(b0['bboxes'])}", flush=True)

    student, teacher, names = build_student_and_teacher(args, device)
    ema = ModelEMA(student) if args.ema else None
    e2e_loss = E2ELoss(student)
    t_head = teacher.model[-1]
    s_head = student.model[-1]

    feats_s, feats_t = {}, {}
    _, s_neck_ids = _attach_neck_hooks(student, feats_s)
    _, t_neck_ids = _attach_neck_hooks(teacher, feats_t)
    n_s_scales = len(s_neck_ids)

    with torch.no_grad():
        dummy_probe = torch.zeros(1, 3, 384, 640, device=device)
        student.eval()
        teacher.eval()
        _ = student(dummy_probe)
        _ = teacher(dummy_probe)
        s_chs = [int(feats_s[k].shape[1]) for k in s_neck_ids]
        t_chs = [int(feats_t[k].shape[1]) for k in t_neck_ids[:n_s_scales]]
        feats_s.clear()
        feats_t.clear()

    adapters = (
        torch.nn.ModuleList([torch.nn.Conv2d(sc, tc, 1, bias=False) for sc, tc in zip(s_chs, t_chs)]).to(device)
        if s_chs != t_chs
        else None
    )
    print(f"[INIT] s_chs={s_chs}, t_chs={t_chs}, use_adapters={adapters is not None}", flush=True)

    # Check initial val baseline
    eval_model = ema.ema if ema is not None else student
    init_val = evaluate_val_knife(eval_model, val_loader, device)
    print(f"[VAL init] {init_val}", flush=True)

    student_params = [p for p in student.parameters() if p.requires_grad]
    param_groups = [{"params": student_params, "lr": args.lr}]
    all_params = list(student_params)
    if adapters is not None:
        ad_params = list(adapters.parameters())
        param_groups.append({"params": ad_params, "lr": max(args.lr, 1e-3)})
        all_params.extend(ad_params)
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    eta_min = max(args.lr * 0.02, 1e-6)

    def _lr_lambda(ep_idx):
        if args.warmup_epochs > 0 and ep_idx < args.warmup_epochs:
            return 0.1 + 0.9 * (ep_idx + 1) / args.warmup_epochs
        t_cur = ep_idx - args.warmup_epochs
        t_tot = max(1, args.epochs - args.warmup_epochs)
        return (eta_min / args.lr) + (1.0 - eta_min / args.lr) * 0.5 * (1.0 + math.cos(math.pi * t_cur / t_tot))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    best_score = (-1.0, -1.0)
    best_ckpt = os.path.join(REPO_DIR, "weights", f"{args.out_stem}_best.pt")
    last_ckpt = os.path.join(REPO_DIR, "weights", f"{args.out_stem}_last.pt")

    for ep in range(args.epochs):
        if args.use_yolo_aug and args.close_mosaic > 0 and ep == (args.epochs - args.close_mosaic):
            train_ds = Stage1LetterboxDataset(train_paths, imgsz=(384, 640), augment=True)
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=(args.workers > 0),
                collate_fn=collate_yolo_batch,
            )
            print(f"[CLOSE-MOSAIC] Switched to Stage1LetterboxDataset (384, 640) at epoch {ep+1}", flush=True)
        ep_t0 = time.perf_counter()
        student.train()
        if adapters is not None:
            adapters.train()
        w_osa = 0.5 * args.osa_weight * (1.0 - math.cos(math.pi * (ep + 1) / args.epochs))
        ep_losses = []

        for step, batch in enumerate(train_loader):
            imgs = batch["img"].to(device, non_blocking=True)
            if imgs.dtype == torch.uint8:
                imgs = imgs.float() / 255.0
            batch_dev = {
                "img": imgs,
                "batch_idx": batch["batch_idx"].to(device),
                "cls": batch["cls"].to(device),
                "bboxes": batch["bboxes"].to(device),
            }
            B = imgs.shape[0]

            _ = student(imgs)
            flist_s = [feats_s[k] for k in s_neck_ids]
            s_o2o = s_head.forward_head(flist_s, **s_head.one2one)
            n_s_anc = s_o2o["scores"].shape[-1]

            with torch.no_grad():
                _ = teacher(imgs)
                flist_t = [feats_t[k] for k in t_neck_ids]
                t_o2o = t_head.forward_head(flist_t, **t_head.one2one)
                t_o2o_s = _slice_pred_scales(t_o2o, n_s_anc, n_s_scales)

            l_sup_vec, _ = e2e_loss.one2one.loss(s_o2o, batch_dev)
            l_sup = l_sup_vec.sum() / B
            has_o2m = (
                args.use_o2m
                and bool(s_head.one2many.get("box_head"))
                and bool(t_head.one2many.get("box_head"))
            )
            if has_o2m:
                s_o2m = s_head.forward_head(flist_s, **s_head.one2many)
                l_o2m_vec, _ = e2e_loss.one2many.loss(s_o2m, batch_dev)
                l_sup = 0.5 * l_sup + 0.5 * (l_o2m_vec.sum() / B)
                with torch.no_grad():
                    t_o2m = t_head.forward_head(flist_t, **t_head.one2many)
                    t_o2m_s = _slice_pred_scales(t_o2m, n_s_anc, n_s_scales)
                l_kd_cls_o2o, l_kd_box_o2o = compute_distill_pair(s_head, s_o2o, t_o2o_s, qfl=False)
                l_kd_cls_o2m, l_kd_box_o2m = compute_distill_pair(s_head, s_o2m, t_o2m_s, qfl=False)
                l_kd_cls = 0.5 * l_kd_cls_o2o + 0.5 * l_kd_cls_o2m
                l_kd_box = 0.5 * l_kd_box_o2o + 0.5 * l_kd_box_o2m
            else:
                l_kd_cls, l_kd_box = compute_distill_pair(s_head, s_o2o, t_o2o_s, qfl=False)

            adapted_s = [ad(fs) for ad, fs in zip(adapters, flist_s)] if adapters is not None else flist_s
            if args.cross_weight > 0:
                cross_in = adapted_s + [ft.detach() for ft in flist_t[n_s_scales:]]
                cross_o2o = _slice_pred_scales(t_head.forward_head(cross_in, **t_head.one2one), n_s_anc, n_s_scales)
                l_cross_cls, l_cross_box = compute_distill_pair(s_head, cross_o2o, t_o2o_s, qfl=True)
            else:
                l_cross_cls = l_cross_box = torch.tensor(0.0, device=device)
            if args.osa_weight > 0:
                l_osa = compute_osa_loss(adapted_s, flist_t[:n_s_scales], batch, device)
            else:
                l_osa = torch.tensor(0.0, device=device)

            loss = (
                args.sup_weight * l_sup
                + args.kd_weight * (l_kd_cls + l_kd_box)
                + args.cross_weight * (l_cross_cls + l_cross_box)
                + w_osa * l_osa
            )
            assert torch.isfinite(loss), f"Non-finite loss at ep={ep+1} step={step}: {loss}"

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 5.0)
            opt.step()
            if ema is not None:
                ema.update(student)
            ep_losses.append(float(loss.item()))

            if args.sanity_check:
                print(f"[SANITY OK] loss={loss.item():.4f} (sup={l_sup.item():.3f}, kd={l_kd_cls.item()+l_kd_box.item():.3f}, cross={l_cross_cls.item()+l_cross_box.item():.3f}, osa={l_osa.item():.3f}, adapters={adapters is not None})", flush=True)
                return

        sched.step()
        ep_sec = time.perf_counter() - ep_t0
        mean_l = float(np.mean(ep_losses))
        save_model = ema.ema if ema is not None else student
        if (ep + 1) == 1 or (ep + 1) % 2 == 0 or (ep + 1) == args.epochs:
            val_m = evaluate_val_knife(save_model, val_loader, device)
            print(f"[EP {ep+1:02d}/{args.epochs:02d}] ({ep_sec:.1f}s) loss={mean_l:.4f} lr={sched.get_last_lr()[0]:.2e} | val={val_m}", flush=True)
            sc = (0.6 * val_m["recall"] + 0.4 * val_m["f1"], val_m["recall"]) if args.save_metric == "rf1" else (val_m["f1"], val_m["recall"])
            if sc >= best_score:
                best_score = sc
                if args.no_quant:
                    torch.save({"model": _clean_copy_for_save(save_model), "names": names}, best_ckpt)
                else:
                    torch.save(save_model.state_dict(), best_ckpt)
                print(f"  -> New best saved to {os.path.basename(best_ckpt)} (F1={val_m['f1']}%, R={val_m['recall']}%)", flush=True)
        else:
            print(f"[EP {ep+1:02d}/{args.epochs:02d}] ({ep_sec:.1f}s) loss={mean_l:.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)

    save_model = ema.ema if ema is not None else student
    if args.no_quant:
        torch.save({"model": _clean_copy_for_save(save_model), "names": names}, last_ckpt)
    else:
        torch.save(save_model.state_dict(), last_ckpt)
    if not args.skip_export:
        loaded = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        if args.no_quant:
            exp_model = loaded["model"]
        else:
            save_model.load_state_dict(loaded, strict=False)
            exp_model = save_model
        export_qad_to_trt(exp_model, args.out_stem, names, quantized=(not args.no_quant), workspace_gb=args.workspace_gb)


if __name__ == "__main__":
    main()
