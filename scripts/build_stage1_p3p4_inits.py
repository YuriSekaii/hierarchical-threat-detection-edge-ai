"""
scripts/build_stage1_p3p4_inits.py

Builds two P3+P4-only Stage 1 YOLO26n architectures (dropping the P5/32 scale used for large objects)
and transfers all matching pretrained weights from `weights/stage1_yolo26n_kd26x_fp16_best.pt`:
  1. `stage1_yolo26n_p3p4_headcut_init.pt`: keeps backbone P5+SPPF+C2PSA for global context,
     drops P5 neck branch (layers 20-22) and P5 Detect head (-29.5% params, -10.3% MACs).
  2. `stage1_yolo26n_p3p4_nop5bb_init.pt`: also drops backbone P5+C2PSA (pure Conv+SPPF on P4,
     zero attention ops for Jetson Nano TRT 8.2.1; -74.8% params, -29.4% MACs).
"""

import os
import sys
import tempfile

import torch
from ultralytics import YOLO

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

NAMES = {0: "hand_grip_knife", 1: "knife", 2: "phone"}

HEADCUT_YAML = """
nc: 3
end2end: True
reg_max: 1
scales:
  n: [0.50, 0.25, 1024]
backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5, 3, True]]
  - [-1, 2, C2PSA, [1024]]
head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, True]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 13], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]]
  - [[16, 19], 1, Detect, [nc]]
"""

NOP5BB_YAML = """
nc: 3
end2end: True
reg_max: 1
scales:
  n: [0.50, 0.25, 1024]
backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, SPPF, [512, 5, 3, True]]
head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, True]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 7], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]]
  - [[10, 13], 1, Detect, [nc]]
"""


def _build_and_transfer(yaml_text: str, tag: str, src_sd: dict, head_src_idx: int, head_dst_idx: int, out_path: str):
    tmp_yaml = os.path.join(tempfile.gettempdir(), f"{tag}-n.yaml")
    with open(tmp_yaml, "w", encoding="utf-8") as f:
        f.write(yaml_text)
    model = YOLO(tmp_yaml, task="detect").model.float().eval()
    model.names = NAMES
    model.end2end = True

    dst_sd = model.state_dict()
    copied = 0
    for k, v in dst_sd.items():
        src_k = k
        # Map new Detect head index (e.g. model.20.* or model.14.*) back to baseline model.23.* for P3/P4 branches (.0 / .1).
        if k.startswith(f"model.{head_dst_idx}."):
            src_k = f"model.{head_src_idx}." + k[len(f"model.{head_dst_idx}."):]
        if src_k in src_sd and src_sd[src_k].shape == v.shape:
            dst_sd[k] = src_sd[src_k].clone()
            copied += 1
    model.load_state_dict(dst_sd)

    # Verify forward pass shape on (1, 3, 384, 640)
    with torch.no_grad():
        head = model.model[-1]
        head.export = True
        head.end2end = True
        out = model(torch.zeros(1, 3, 384, 640))
        head.export = False
        head.shape = None
    assert tuple(out.shape) == (1, 300, 6), f"Unexpected export output shape for {tag}: {tuple(out.shape)}"

    torch.save({"model": model.cpu(), "names": NAMES}, out_path)
    print(f"[BUILD] {tag}: transferred {copied}/{len(dst_sd)} tensors -> {out_path} (export_out={tuple(out.shape)})")


def main():
    wdir = os.path.join(REPO_DIR, "weights")
    base_pt = os.path.join(wdir, "stage1_yolo26n_kd26x_fp16_best.pt")
    ckpt = torch.load(base_pt, map_location="cpu", weights_only=False)
    base_model = ckpt["model"].float().eval()
    src_sd = base_model.state_dict()

    _build_and_transfer(
        HEADCUT_YAML,
        "yolo26-p3p4-headcut",
        src_sd,
        head_src_idx=23,
        head_dst_idx=20,
        out_path=os.path.join(wdir, "stage1_yolo26n_p3p4_headcut_init.pt"),
    )
    _build_and_transfer(
        NOP5BB_YAML,
        "yolo26-p3p4-nop5bb",
        src_sd,
        head_src_idx=23,
        head_dst_idx=14,
        out_path=os.path.join(wdir, "stage1_yolo26n_p3p4_nop5bb_init.pt"),
    )


if __name__ == "__main__":
    main()
