"""
scripts/prune_stage1_isomorphic.py

Step 3: Hardware-aligned structured channel pruning on Stage 1 YOLO26s using
torch-pruning DepGraph + Isomorphic Pruning (round_to=32), targeting 25-30% FLOPs cut.
Excludes stem (model.0), C2PSA (model.10), P3 exit (model.16), model.22 PSABlock, and Detect (model.23).
Never overwrites shipped weights/.
"""

import argparse
import copy
import os
import sys
import types

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics import YOLO

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from src.prune_utils import C3k2Pruned


def _split_c3k2_for_depgraph(model: nn.Module):
    """Replace C3k2.cv1.chunk(2,1) with explicit cv1_a, cv1_b so DepGraph traces cleanly."""
    for mod in model.modules():
        if type(mod).__name__ == "C3k2":
            c = mod.cv1.conv.out_channels // 2
            mod.cv1_a = copy.deepcopy(mod.cv1)
            mod.cv1_b = copy.deepcopy(mod.cv1)
            mod.cv1_a.conv = nn.Conv2d(mod.cv1.conv.in_channels, c, 1, 1, bias=False)
            mod.cv1_b.conv = nn.Conv2d(mod.cv1.conv.in_channels, c, 1, 1, bias=False)
            mod.cv1_a.conv.weight.data.copy_(mod.cv1.conv.weight.data[:c])
            mod.cv1_b.conv.weight.data.copy_(mod.cv1.conv.weight.data[c:])
            for sub, sl in ((mod.cv1_a.bn, slice(None, c)), (mod.cv1_b.bn, slice(c, None))):
                sub.num_features = c
                sub.weight = nn.Parameter(mod.cv1.bn.weight.data[sl].clone())
                sub.bias = nn.Parameter(mod.cv1.bn.bias.data[sl].clone())
                sub.running_mean = mod.cv1.bn.running_mean[sl].clone()
                sub.running_var = mod.cv1.bn.running_var[sl].clone()
            del mod.cv1

            def _fwd(self, x):
                y = [self.cv1_a(x), self.cv1_b(x)]
                y.extend(sub(y[-1]) for sub in self.m)
                return self.cv2(torch.cat(y, 1))

            mod.forward = types.MethodType(_fwd, mod)


def _merge_c3k2_after_pruning(model: nn.Module):
    """Merge cv1_a + cv1_b back into a single cv1 Conv+BN+SiLU using picklable C3k2Pruned."""
    for parent in model.modules():
        for name, mod in list(parent.named_children()):
            if type(mod).__name__ == "C3k2" and hasattr(mod, "cv1_a"):
                ca = mod.cv1_a.conv.out_channels
                cb = mod.cv1_b.conv.out_channels
                in_c = mod.cv1_a.conv.in_channels
                merged = copy.deepcopy(mod.cv1_a)
                merged.conv = nn.Conv2d(in_c, ca + cb, 1, 1, bias=False)
                merged.conv.weight.data[:ca].copy_(mod.cv1_a.conv.weight.data)
                merged.conv.weight.data[ca:].copy_(mod.cv1_b.conv.weight.data)
                merged.bn = nn.BatchNorm2d(ca + cb, eps=mod.cv1_a.bn.eps, momentum=mod.cv1_a.bn.momentum)
                merged.bn.weight.data[:ca].copy_(mod.cv1_a.bn.weight.data)
                merged.bn.weight.data[ca:].copy_(mod.cv1_b.bn.weight.data)
                merged.bn.bias.data[:ca].copy_(mod.cv1_a.bn.bias.data)
                merged.bn.bias.data[ca:].copy_(mod.cv1_b.bn.bias.data)
                merged.bn.running_mean[:ca].copy_(mod.cv1_a.bn.running_mean)
                merged.bn.running_mean[ca:].copy_(mod.cv1_b.bn.running_mean)
                merged.bn.running_var[:ca].copy_(mod.cv1_a.bn.running_var)
                merged.bn.running_var[ca:].copy_(mod.cv1_b.bn.running_var)
                mod.cv1 = merged
                del mod.cv1_a
                del mod.cv1_b
                setattr(parent, name, C3k2Pruned(mod, ca, cb))


class _TraceWrap(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        o = self.net(x)
        if isinstance(o, dict):
            if "kpts" in o:
                return (o["boxes"], o["scores"], o["kpts"], o["kpts_sigma"], *o["feats"])
            return (o["boxes"], o["scores"], *o["feats"])
        return o


def prune_model(base_model: nn.Module, ratio: float, example_inputs: torch.Tensor, round_to: int = 32):
    m = copy.deepcopy(base_model).cpu().float()
    for p in m.parameters():
        p.requires_grad = True
    m.end2end = False
    m.model[-1].end2end = False
    m.model[-1].export = False
    m.train()

    _split_c3k2_for_depgraph(m)
    w = _TraceWrap(m).train()

    ignored = [
        m.model[0],               # stem Conv
        m.model[10],              # C2PSA spatial attention
        m.model[16],              # P3 stride-8 neck exit
        m.model[22].m[0][1],      # PSABlock in final neck C3k2
        m.model[23],              # Detect head
    ]

    imp = tp.importance.GroupMagnitudeImportance(p=2)
    pruner = tp.pruner.MagnitudePruner(
        w,
        example_inputs=example_inputs,
        importance=imp,
        iterative_steps=1,
        pruning_ratio=ratio,
        global_pruning=True,
        isomorphic=True,
        round_to=round_to,
        ignored_layers=ignored,
    )
    pruner.step()
    _merge_c3k2_after_pruning(m)
    m.end2end = True
    m.model[-1].end2end = True
    m.eval()
    return m


def verify_pruned_model(
    m: nn.Module,
    example_inputs: torch.Tensor,
    tmp_onnx: str,
    orig_out_ch: dict,
    task: str = "detect",
    expected_shapes: dict = None,
    round_to: int = 32,
):
    non_mult = []
    for name, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d):
            if any(name.startswith(p) for p in ("model.0.", "model.10.", "model.16.", "model.22.m.0.1.", "model.23.")):
                continue
            if mod.out_channels % round_to != 0 and mod.out_channels != orig_out_ch.get(name):
                non_mult.append((name, mod.out_channels))
    assert not non_mult, f"Pruned Conv2d out_channels not multiple of {round_to}: {non_mult}"

    feats = {}
    handles = [
        m.model[idx].register_forward_hook(lambda mod, inp, out, k=idx: feats.__setitem__(k, tuple(out.shape)))
        for idx in (16, 19, 22)
    ]

    m.train()
    m.model[-1].export = False
    out_tr = m(example_inputs)
    assert isinstance(out_tr, dict) and "one2many" in out_tr and "one2one" in out_tr
    if expected_shapes is None:
        expected_shapes = {16: (1, 128, 48, 80), 19: (1, 256, 24, 40), 22: (1, 512, 12, 20)}
    assert feats == expected_shapes, f"Unexpected neck exit shapes: {feats} != {expected_shapes}"
    for h in handles:
        h.remove()

    m.eval()
    m.end2end = True
    head = m.model[-1]
    head.export = True
    head.format = "onnx"
    head.end2end = True
    head.max_det = 300
    head.shape = None
    with torch.no_grad():
        out_ev = m(example_inputs)
    expected_dim = 57 if task == "pose" else 6
    assert tuple(out_ev.shape) == (1, 300, expected_dim), f"Unexpected eval output shape: {out_ev.shape}"

    with torch.no_grad():
        torch.onnx.export(m, example_inputs, tmp_onnx, opset_version=17, input_names=["images"], output_names=["output0"])
    if os.path.exists(tmp_onnx):
        os.remove(tmp_onnx)

    head.export = False
    head.shape = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=os.path.join(REPO_DIR, "weights", "stage1_repro846_kdgtclean_p250.pt"))
    parser.add_argument("--out", type=str, default=os.path.join(REPO_DIR, "weights", "stage1_repro846_kdgtclean_p250_pruned30_init.pt"))
    parser.add_argument("--target-min", type=float, default=0.25)
    parser.add_argument("--target-max", type=float, default=0.30)
    parser.add_argument("--task", type=str, choices=["detect", "pose"], default="detect")
    parser.add_argument("--round-to", type=int, default=32)
    args = parser.parse_args()

    ckpt_obj = torch.load(args.weights, map_location="cpu", weights_only=False)
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj and "train_args" not in ckpt_obj:
        base_model = ckpt_obj["model"].cpu().float().eval()
        names = ckpt_obj.get("names", {0: "person"})
    else:
        yolo = YOLO(args.weights, task=args.task)
        base_model = yolo.model.cpu().float().eval()
        names = yolo.names if isinstance(yolo.names, dict) else dict(enumerate(yolo.names))
    example_inputs = torch.randn(1, 3, 384, 640)

    base_macs, base_params = tp.utils.count_ops_and_params(base_model, example_inputs)
    print(f"[BASE] MACs={base_macs/1e9:.3f}G, Params={base_params/1e6:.3f}M", flush=True)

    best_cand = None
    for ratio in [0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.30, 0.35, 0.40, 0.45]:
        cand = prune_model(base_model, ratio, example_inputs, round_to=args.round_to)
        macs, params = tp.utils.count_ops_and_params(cand, example_inputs)
        cut = 1.0 - macs / base_macs
        pcut = 1.0 - params / base_params
        print(f"  ratio={ratio:.2f} -> MACs={macs/1e9:.3f}G (-{cut*100:.1f}%), Params={params/1e6:.3f}M (-{pcut*100:.1f}%)", flush=True)
        if args.target_min <= cut <= args.target_max:
            best_cand = (ratio, cand, macs, params, cut, pcut)
            break
        if best_cand is None or abs(cut - 0.5 * (args.target_min + args.target_max)) < abs(best_cand[4] - 0.5 * (args.target_min + args.target_max)):
            best_cand = (ratio, cand, macs, params, cut, pcut)

    ratio, pruned, macs, params, cut, pcut = best_cand
    print(f"[SELECTED] ratio={ratio:.2f}, MACs={macs/1e9:.3f}G (-{cut*100:.1f}%), Params={params/1e6:.3f}M (-{pcut*100:.1f}%)", flush=True)

    orig_out_ch = {n: mod.out_channels for n, mod in base_model.named_modules() if isinstance(mod, nn.Conv2d)}
    orig_neck_shapes = {}
    neck_hooks = [
        base_model.model[idx].register_forward_hook(lambda _m, _i, out, k=idx: orig_neck_shapes.__setitem__(k, tuple(out.shape)))
        for idx in (16, 19, 22)
    ]
    with torch.no_grad():
        base_model(example_inputs)
    for h in neck_hooks:
        h.remove()
    tmp_onnx = args.out.replace(".pt", "_tmp_check.onnx")
    verify_pruned_model(
        pruned,
        example_inputs,
        tmp_onnx,
        orig_out_ch,
        task=args.task,
        expected_shapes=orig_neck_shapes,
        round_to=args.round_to,
    )
    print(f"[VERIFY] round_to={args.round_to}, neck shapes, train/eval forward, and CPU ONNX export all OK!", flush=True)

    torch.save(
        {
            "model": pruned.cpu(),
            "names": names,
            "base_macs": float(base_macs),
            "pruned_macs": float(macs),
            "base_params": int(base_params),
            "pruned_params": int(params),
            "macs_cut": float(cut),
            "pruning_ratio": float(ratio),
        },
        args.out,
    )
    print(f"[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
