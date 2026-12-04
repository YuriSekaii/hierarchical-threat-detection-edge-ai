"""
Unified frame-exact Stage 2 evaluator and trainer on relabeled real datasets.

Subcommands:
  python scripts/stage2_relabel_bench.py --selftest
  python scripts/stage2_relabel_bench.py bench_before [--device cuda:0]
  python scripts/stage2_relabel_bench.py train_and_bench [--device cuda:0] [--seeds 1,2,3] [--steps 1200]
  python scripts/stage2_relabel_bench.py deploy [--device cuda:0]
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "scripts"))

import train_stage2_sim as T  # noqa: E402
from src.distillation_losses import RelationalKDLoss  # noqa: E402
from stage2_relabel_sheets import load_manifest, load_skeleton  # noqa: E402

OUT_DIR = os.path.join(REPO_DIR, "results", "stage2_relabel")
INTERVALS_CSV = os.path.join(REPO_DIR, "data", "stage2_relabel", "intervals.csv")
W = 50
STRIDE = 10
NC = len(T.CLASSES)
CLS_TO_ID = {c: i for i, c in enumerate(T.CLASSES)}


def load_intervals(path=INTERVALS_CSV):
    by_clip = {}
    splits = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            splits[r["clip_id"]] = r["split"]
            if int(r["is_violent"]) == 1:
                by_clip.setdefault(r["clip_id"], []).append({
                    "event_idx": int(r["event_idx"]),
                    "hand_move_start": int(r["hand_move_start"]),
                    "clear_start": int(r["clear_start"]),
                    "violent_end": int(r["violent_end"]),
                    "action_class": r["action_class"],
                    "source_intent": r["source_intent"],
                    "confidence": r["confidence"],
                })
    return by_clip, splits


def label_window_exact(w_start, w_end, events):
    """Exact user rule for window [w_start, w_end] (inclusive):
    Violent (y=1) iff exists event with w_end >= clear_start and w_start <= violent_end.
    Returns (y, cls_id, event_idx, is_pre_onset, is_post_end).
    """
    best_ov = 0
    best_ev = None
    for ev in events:
        ov = min(w_end, ev["violent_end"]) - max(w_start, ev["clear_start"]) + 1
        if ov > 0 and ov > best_ov:
            best_ov = ov
            best_ev = ev
    if best_ev is not None:
        cid = CLS_TO_ID.get(best_ev["action_class"], 1)
        return 1, cid, best_ev["event_idx"], False, False
    pre = any(ev["hand_move_start"] <= w_end < ev["clear_start"] for ev in events)
    post = any(ev["violent_end"] < w_start <= ev["violent_end"] + 30 for ev in events)
    return 0, 0, -1, pre, post


def build_eval_sets(manifest, by_clip):
    sets = {k: ([], []) for k in ("cal", "test14", "test31", "test_confuser")}
    for entry in manifest:
        spl = entry["split"]
        if spl not in sets:
            continue
        cid = entry["clip_id"]
        k = load_skeleton(entry)
        nf = min(entry["total_frames"], len(k))
        evs = by_clip.get(cid, [])
        starts = list(range(0, nf - W + 1, STRIDE))
        if nf >= W and starts[-1] != nf - W:
            starts.append(nf - W)
        for s in starts:
            if (np.abs(k[s:s + W]).sum(-1) > 1e-3).sum() >= 40:
                y, cls_id, ev_idx, pre, post = label_window_exact(s, s + W - 1, evs)
                sid = f"{cid}#{ev_idx}" if ev_idx >= 0 else None
                sets[spl][0].append((cid, s, s + W - 1, y, cls_id, sid, pre, post))
                sets[spl][1].append(T.live_prep(k[s:s + W]))
    return {k: (m, np.stack(ws).astype(np.float32)) for k, (m, ws) in sets.items()}


def build_train_windows(manifest, by_clip):
    X, Y = [], []
    for entry in manifest:
        if entry["split"] != "train":
            continue
        cid = entry["clip_id"]
        k = load_skeleton(entry)
        nf = min(entry["total_frames"], len(k))
        evs = by_clip.get(cid, [])

        if nf <= W:
            if (np.abs(k[:nf]).sum(-1) > 1e-3).sum() >= min(15, nf):
                w = np.zeros((W, 17, 2), np.float32)
                w[:nf] = T.live_prep(k[:nf])
                y, cls_id, *_ = label_window_exact(0, nf - 1, evs)
                X.append(w)
                Y.append(cls_id if y == 1 else 0)
            continue

        seen_starts = set()

        def add_s(s, expect_y=None):
            if s in seen_starts or s < 0 or s + W > nf:
                return
            if (np.abs(k[s:s + W]).sum(-1) > 1e-3).sum() < 40:
                return
            y, cls_id, *_ = label_window_exact(s, s + W - 1, evs)
            if expect_y is not None and y != expect_y:
                return
            seen_starts.add(s)
            X.append(T.live_prep(k[s:s + W]))
            Y.append(cls_id if y == 1 else 0)

        # 1. Uniform stride-10 grid over entire take/clip
        for s in range(0, nf - W + 1, STRIDE):
            add_s(s)
        add_s(nf - W)

        # 2. Boundary-aware positive & hard-negative sampling around each violent event
        for ev in evs:
            c0, c1 = ev["clear_start"], ev["violent_end"]
            for s in range(max(0, c0 - W + 1), min(nf - W, c1) + 1, 5):
                add_s(s, expect_y=1)
            for s in (c0 - W, c0 - W - 5, c0 - W - 10, c1 + 1, c1 + 6, c1 + 11):
                add_s(s, expect_y=0)

    return np.stack(X).astype(np.float32), np.array(Y, dtype=np.int64)


@torch.no_grad()
def run_model(m, kind, Wn, dev, bs=128):
    logits, feats = [], []
    for i in range(0, len(Wn), bs):
        n, v = T.normalize_batch(torch.from_numpy(Wn[i:i + bs]).to(dev))
        l, f = m(T.model_input(kind, n, v), return_features=True)
        logits.append(l.float().reshape(-1).cpu())
        feats.append(f.float().cpu())
    return torch.cat(logits), torch.cat(feats)


def measure_exact(meta, score, bounds):
    y = np.array([m[3] for m in meta], dtype=int)
    pre = np.array([m[6] for m in meta], dtype=bool)
    post = np.array([m[7] for m in meta], dtype=bool)
    mins = (y == 0).sum() * STRIDE / 1800.0
    ev_max = {}
    for m, q in zip(meta, score):
        if m[3] == 1:
            ev_max[m[5]] = max(ev_max.get(m[5], -1e18), float(q))
    smax = np.array(list(ev_max.values()))
    out = {
        "windows_total": int(len(y)),
        "windows_violent": int((y == 1).sum()),
        "windows_normal": int((y == 0).sum()),
        "events_total": int(len(ev_max)),
        "normal_min": round(float(mins), 2),
        "auc_window": float(roc_auc_score(y, score)) if (y == 1).any() and (y == 0).any() else None,
    }
    for name, thr in bounds.items():
        pred = (score >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        fpr = fp / max(fp + tn, 1)
        pre_fp = float(pred[pre].mean()) if pre.any() else 0.0
        post_fp = float(pred[post].mean()) if post.any() else 0.0
        # Event-level FA (>150 frames apart)
        fa_ev, last = 0, {}
        for m, p in zip(meta, pred):
            if m[3] == 0 and p == 1:
                if m[1] - last.get(m[0], -10 ** 9) > 150:
                    fa_ev += 1
                last[m[0]] = m[1]
        caught = int((smax >= thr).sum()) if len(smax) else 0
        out[name] = {
            "thr": float(thr),
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "fpr": round(fpr, 4),
            "pre_onset_fpr": round(pre_fp, 4), "post_end_fpr": round(post_fp, 4),
            "events_caught": caught, "fa_events": fa_ev,
            "fa_per_min": round(fa_ev / max(mins, 1e-9), 2),
        }
    return out


def cal_bounds(cal_meta, cal_score):
    y = np.array([m[3] for m in cal_meta], dtype=int)
    s_norm = cal_score[y == 0]
    ev_max = {}
    for m, q in zip(cal_meta, cal_score):
        if m[3] == 1:
            ev_max[m[5]] = max(ev_max.get(m[5], -1e18), float(q))
    s_att = np.array(list(ev_max.values()))
    # Best F1 threshold on calibration set
    best_thr, best_f1 = float(np.quantile(s_norm, 0.99)), -1.0
    for thr in np.quantile(cal_score, np.linspace(0.5, 0.995, 100)):
        pred = (cal_score >= thr).astype(int)
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, best_thr = float(f1), float(thr)
    return {
        "normal_q99": float(np.quantile(s_norm, 0.99)),
        "normal_bound": float(s_norm.max() + 1e-6),
        "best_f1_cal": best_thr,
        "attack_bound": float(np.quantile(s_att, 0.10)) if len(s_att) else float(np.quantile(s_norm, 0.99)),
    }


def eval_suite(sets, dev):
    results = {}
    # 1. Live cascade (shipped)
    live = T.Cascade("old", dev)
    P = {k: live.probs(Wn) for k, (_, Wn) in sets.items()}
    sc_live = {k: live.alarm(P[k]).astype(np.float32) for k in sets}
    results["live_cascade_shipped"] = {k: measure_exact(sets[k][0], sc_live[k], {"shipped": 0.5}) for k in ("test14", "test31", "test_confuser")}

    # 2. sim3
    sim3 = []
    for name in ("old", "fixed", "mix"):
        m = T.build("t3").to(dev)
        m.load_state_dict(torch.load(os.path.join(REPO_DIR, "weights", f"stgcn_sim3_{name}.pth"), map_location=dev, weights_only=True))
        ref = torch.load(os.path.join(REPO_DIR, "weights", f"reference_data_stgcn_sim3_{name}.pt"), map_location="cpu", weights_only=False)
        sim3.append((m.eval(), ref))
    sc_sim3 = {k: np.mean([T.rmd(run_model(m, "t3", Wn, dev)[1], ref).numpy() - float(ref["optimal_threshold"]) for m, ref in sim3], 0)
               for k, (_, Wn) in sets.items()}
    b_sim3 = {"shipped": 0.0, **cal_bounds(sets["cal"][0], sc_sim3["cal"])}
    results["sim3"] = {k: measure_exact(sets[k][0], sc_sim3[k], b_sim3) for k in ("test14", "test31", "test_confuser")}

    # 3. exp_segments_clips & exp_segments_all
    cal_y0 = np.array([m[3] == 0 for m in sets["cal"][0]])
    for exp_name in ("exp_segments_clips", "exp_segments_all"):
        d = os.path.join(REPO_DIR, "results", "train_sim", exp_name)
        if not os.path.exists(d):
            continue
        out_s, rmd_s = {k: [] for k in sets}, {k: [] for k in sets}
        for kind in ("t3", "t1", "t2"):
            m = T.build(kind).to(dev)
            m.load_state_dict(torch.load(os.path.join(d, f"{kind}_s1.pth"), map_location=dev, weights_only=True))
            m.eval()
            ref = torch.load(os.path.join(d, f"{kind}_s1_ref.pt"), map_location="cpu", weights_only=False)
            res = {k: run_model(m, kind, Wn, dev) for k, (_, Wn) in sets.items()}
            for store, vals in ((out_s, {k: v[0].numpy() for k, v in res.items()}),
                                (rmd_s, {k: T.rmd(v[1], ref).numpy() for k, v in res.items()})):
                mu, sd = vals["cal"][cal_y0].mean(), vals["cal"][cal_y0].std() + 1e-6
                for k in sets:
                    store[k].append((vals[k] - mu) / sd)
        for tag, store in (("output_blend", out_s), ("rmd_blend", rmd_s)):
            sc = {k: np.mean(store[k], 0) for k in sets}
            b = cal_bounds(sets["cal"][0], sc["cal"])
            results[f"{exp_name}:{tag}"] = {k: measure_exact(sets[k][0], sc[k], b) for k in ("test14", "test31", "test_confuser")}
    return results


def fit_three(X, Y, kind, seed, dev, steps=1200, bs=48, teacher=None):
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    m, head = T.build(kind).to(dev), nn.Linear(256, NC).to(dev)
    opt = torch.optim.AdamW(list(m.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.08)
    rkd = RelationalKDLoss(w_dist=1.0, w_angle=2.0).to(dev) if teacher is not None else None
    pools = [np.flatnonzero(Y == c) for c in range(NC)]
    pools = [pools[0]] + [p for p in pools[1:] if len(p)]
    per = [bs // 2] + [max(1, (bs // 2) // (len(pools) - 1))] * (len(pools) - 1)
    Xt, Yt = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
    m.train()
    for _ in range(steps):
        idx = torch.from_numpy(np.concatenate([rng.choice(p, k) for p, k in zip(pools, per)])).to(dev)
        n, v = T.augment(*T.normalize_batch(Xt[idx]), gen)
        y = Yt[idx]
        logit, f = m(T.model_input(kind, n, v), return_features=True)
        loss = F.cross_entropy(head(f), y, label_smoothing=0.05) + 0.5 * F.binary_cross_entropy_with_logits(
            logit.squeeze(-1), (y > 0).float()) + 0.5 * T.batch_hard_triplet(f, y)
        if teacher is not None:
            with torch.no_grad():
                _, ft = teacher(T.coords_input(n), return_features=True)
            loss = loss + 20.0 * rkd(f, ft)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        sched.step()
    return m.eval()


def reference(f, y, eps=1e-2):
    f0 = f[y == 0]
    mu_0 = f0.mean(0, keepdim=True)
    d0 = f0 - mu_0
    eye = torch.eye(f.shape[1])
    mus, inv = [], []
    for c in range(1, NC):
        fc = f[y == c]
        if len(fc) < 2:
            continue
        mus.append(fc.mean(0))
        dc = fc - mus[-1]
        inv.append(torch.linalg.pinv(dc.T @ dc / (len(fc) - 1) + eps * eye))
    return {
        "mu_0": mu_0, "mu_c": torch.stack(mus),
        "inv_Sigma_0": torch.linalg.pinv(d0.T @ d0 / (len(f0) - 1) + eps * eye),
        "inv_Sigma_c": torch.stack(inv),
    }


def print_summary(tag, res):
    print(f"\n== {tag} ==")
    for spl in ("test14", "test31", "test_confuser"):
        r = res[spl]
        line = f"  {spl:13s} | win={r['windows_violent']}/{r['windows_total']} ev={r['events_total']} AUC={r['auc_window']:.3f}"
        for b in ("shipped", "normal_q99", "best_f1_cal"):
            if b in r:
                m = r[b]
                line += (f" | {b}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
                         f"TP={m['TP']} FP={m['FP']} preFP={m['pre_onset_fpr']:.3f} postFP={m['post_end_fpr']:.3f} "
                         f"ev={m['events_caught']}/{r['events_total']} FA={m['fa_events']}")
        print(line)


def selftest():
    evs = [{"event_idx": 0, "hand_move_start": 25, "clear_start": 35, "violent_end": 55, "action_class": "thrust"}]
    # Case 1: all 50 frames in normal range [0..24] or [56..105] -> 0
    assert label_window_exact(56, 105, evs)[0] == 0
    # Case 2: contains 25..34 only (w_end <= 34) -> 0
    assert label_window_exact(-15, 34, evs)[0] == 0
    assert label_window_exact(0, 34, evs)[0] == 0
    # Case 3: contains 25..35+ -> 1
    assert label_window_exact(-14, 35, evs)[0] == 1
    assert label_window_exact(0, 49, evs)[0] == 1
    # Case 4: contains 35..54- -> 1
    assert label_window_exact(35, 54, evs)[0] == 1
    assert label_window_exact(5, 54, evs)[0] == 1
    # Case 5: contains 35..55+ -> 1
    assert label_window_exact(35, 84, evs)[0] == 1
    assert label_window_exact(6, 55, evs)[0] == 1
    assert label_window_exact(55, 104, evs)[0] == 1
    # Case 6: contains 56-onward -> 0
    assert label_window_exact(56, 105, evs)[0] == 0

    # Leakage check if intervals.csv exists
    if os.path.exists(INTERVALS_CSV):
        _, splits = load_intervals()
        tr = {k for k, v in splits.items() if v == "train"}
        ev = {k for k, v in splits.items() if v in ("cal", "test14", "test31", "test_confuser")}
        assert not (tr & ev), f"Train/eval overlap: {tr & ev}"
    print("selftest ok: all 6 boundary cases and zero train/eval leakage verified")


def deploy(sets, dev):
    import shutil
    from export_onnx_models import export_stage2b_relabel
    from src.engine_builder import ensure_engine
    from src.skeleton_utils import normalize_skeleton_clip
    from src.stage2b_staircase import Stage2bStaircaseEngine

    save_dir = os.path.join(REPO_DIR, "results", "train_sim", "exp_relabel_v1")
    weights_dir = os.path.join(REPO_DIR, "weights")
    deploy_map = {
        "t1": ("poseconv3d_tier3_relabel_v1.pth", "reference_data_poseconv3d_tier3_relabel_v1.pt", "poseconv3d_tier3_relabel_v1.onnx", "poseconv3d_tier3_relabel_v1.engine"),
        "t2": ("poseconv3d_dt3_relabel_v1.pth", "reference_data_poseconv3d_dt3_relabel_v1.pt", "poseconv3d_dt3_relabel_v1.onnx", "poseconv3d_dt3_relabel_v1.engine"),
        "t3": ("stgcn_relabel_v1.pth", "reference_data_stgcn_relabel_v1.pt", "stgcn_relabel_v1.onnx", "stgcn_relabel_v1.engine"),
    }

    cal_y0 = np.array([m[3] == 0 for m in sets["cal"][0]])
    cal_z = []
    stats = {}
    for kind in ("t1", "t2", "t3"):
        m = T.build(kind).to(dev)
        src_pth = os.path.join(save_dir, f"{kind}_s1.pth")
        m.load_state_dict(torch.load(src_pth, map_location=dev, weights_only=True))
        m.eval()
        cal_logits = run_model(m, kind, sets["cal"][1], dev)[0].numpy()
        mu = float(cal_logits[cal_y0].mean())
        sd = float(cal_logits[cal_y0].std() + 1e-6)
        cal_z.append((cal_logits - mu) / sd)
        stats[kind] = (src_pth, os.path.join(save_dir, f"{kind}_s1_ref.pt"), mu, sd)

    b = cal_bounds(sets["cal"][0], np.mean(cal_z, 0))
    print(f"[deploy] cal bounds: normal_q99={b['normal_q99']:.4f} best_f1_cal={b['best_f1_cal']:.4f} normal_bound={b['normal_bound']:.4f}")

    for kind, (pth_name, ref_name, _, _) in deploy_map.items():
        src_pth, src_ref, mu, sd = stats[kind]
        shutil.copyfile(src_pth, os.path.join(weights_dir, pth_name))
        ref = torch.load(src_ref, map_location="cpu", weights_only=False)
        ref.update({
            "version": f"{kind}_relabel_v1",
            "score_mode": "logit",
            "logit_mean": mu,
            "logit_std": sd,
            "optimal_threshold": float(b["normal_q99"]),
            "thr_normal_q99": float(b["normal_q99"]),
            "thr_best_f1_cal": float(b["best_f1_cal"]),
            "thr_normal_bound": float(b["normal_bound"]),
            "classes": T.CLASSES[1:],
        })
        torch.save(ref, os.path.join(weights_dir, ref_name))
    print("[deploy] Saved .pth and reference_data_*.pt to weights/")

    export_stage2b_relabel()
    for _, _, onnx_name, eng_name in deploy_map.values():
        eng_path = os.path.join(weights_dir, eng_name)
        if os.path.exists(eng_path):
            os.remove(eng_path)
        ensure_engine(os.path.join(weights_dir, onnx_name), eng_path, workspace_gb=1.0)

    # Full PyTorch vs TensorRT parity verification through Stage2bStaircaseEngine.evaluate_clip
    norm_sets = {
        spl: (sets[spl][0], [torch.from_numpy(normalize_skeleton_clip(w)).float() for w in sets[spl][1]])
        for spl in ("test14", "test31", "test_confuser")
    }
    parity = {"cal_bounds": b, "backends": {}}
    probs_by_backend = {}
    for backend in ("pytorch", "tensorrt"):
        eng = Stage2bStaircaseEngine(device=dev, backend=backend)
        probs_by_backend[backend] = {}
        parity["backends"][backend] = {}
        for spl, (meta, clips) in norm_sets.items():
            # Warmup
            for w in clips[:3]:
                eng.evaluate_clip(w)
            probs, lats = [], []
            for w in clips:
                t0 = time.perf_counter()
                r = eng.evaluate_clip(w)
                lats.append((time.perf_counter() - t0) * 1000.0)
                probs.append(float(r["confidence"]))
            probs_arr = np.array(probs, dtype=np.float64)
            probs_by_backend[backend][spl] = probs_arr
            m_res = measure_exact(meta, probs_arr, {"normal_q99": 0.5})
            m_res["median_clip_ms"] = round(float(np.median(lats)), 3)
            m_res["p95_clip_ms"] = round(float(np.percentile(lats, 95)), 3)
            parity["backends"][backend][spl] = m_res
        print_summary(f"deploy:{backend}", parity["backends"][backend])

    # Check exact seed-1 match vs bench_after.json & PyTorch vs TensorRT diff
    after_path = os.path.join(OUT_DIR, "bench_after.json")
    if os.path.exists(after_path):
        seed1 = json.load(open(after_path, encoding="utf-8"))["per_seed"][0]["output_blend"]
        for spl in ("test14", "test31", "test_confuser"):
            got = parity["backends"]["pytorch"][spl]["normal_q99"]
            exp = seed1[spl]["normal_q99"]
            for k in ("TP", "FP", "TN", "FN"):
                assert got[k] == exp[k], f"Seed-1 PyTorch mismatch on {spl} {k}: {got[k]} vs {exp[k]}"
        print("[deploy] PyTorch Stage2bStaircaseEngine matches bench_after.json seed-1 output_blend normal_q99 exactly.")

    parity["max_abs_prob_diff"] = {
        spl: round(float(np.max(np.abs(probs_by_backend["pytorch"][spl] - probs_by_backend["tensorrt"][spl]))), 6)
        for spl in ("test14", "test31", "test_confuser")
    }
    print(f"[deploy] Max |PyTorch - TensorRT| prob diff: {parity['max_abs_prob_diff']}")

    out_p = os.path.join(OUT_DIR, "deploy_parity.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(parity, f, indent=1)
    print(f"Saved -> {out_p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["bench_before", "train_and_bench", "deploy"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    dev = torch.device(args.device)
    manifest = load_manifest()
    by_clip, _ = load_intervals()
    sets = build_eval_sets(manifest, by_clip)
    for k, (m, _) in sets.items():
        print(f"[eval set] {k:13s}: {len(m)} windows (violent={sum(x[3] for x in m)}, normal={sum(1-x[3] for x in m)}, events={len({x[5] for x in m if x[5]})})")

    if args.cmd == "bench_before":
        res = eval_suite(sets, dev)
        for tag, r in res.items():
            print_summary(tag, r)
        out_p = os.path.join(OUT_DIR, "bench_before.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(f"Saved -> {out_p}")
    elif args.cmd == "train_and_bench":
        X, Y = build_train_windows(manifest, by_clip)
        print(f"[train] {len(X)} windows per class: {dict(zip(T.CLASSES, np.bincount(Y, minlength=NC).tolist()))}", flush=True)
        seeds = [int(s) for s in args.seeds.split(",")]
        per_seed = []
        cal_y0 = np.array([m[3] == 0 for m in sets["cal"][0]])
        save_dir = os.path.join(REPO_DIR, "results", "train_sim", "exp_relabel_v1")
        os.makedirs(save_dir, exist_ok=True)
        for seed in seeds:
            t3 = fit_three(X, Y, "t3", seed, dev, steps=args.steps)
            t1 = fit_three(X, Y, "t1", seed, dev, steps=args.steps)
            t2 = fit_three(X, Y, "t2", seed, dev, steps=args.steps, teacher=t3)
            out_s, rmd_s = {k: [] for k in sets}, {k: [] for k in sets}
            for kind, m in (("t3", t3), ("t1", t1), ("t2", t2)):
                ref = reference(run_model(m, kind, X, dev)[1], torch.from_numpy(Y))
                res = {k: run_model(m, kind, Wn, dev) for k, (_, Wn) in sets.items()}
                for store, vals in ((out_s, {k: v[0].numpy() for k, v in res.items()}),
                                    (rmd_s, {k: T.rmd(v[1], ref).numpy() for k, v in res.items()})):
                    mu, sd = vals["cal"][cal_y0].mean(), vals["cal"][cal_y0].std() + 1e-6
                    for k in sets:
                        store[k].append((vals[k] - mu) / sd)
                if seed == seeds[0]:
                    torch.save(m.state_dict(), os.path.join(save_dir, f"{kind}_s1.pth"))
                    torch.save(ref, os.path.join(save_dir, f"{kind}_s1_ref.pt"))
            seed_res = {}
            for tag, store in (("output_blend", out_s), ("rmd_blend", rmd_s)):
                sc = {k: np.mean(store[k], 0) for k in sets}
                b = cal_bounds(sets["cal"][0], sc["cal"])
                seed_res[tag] = {k: measure_exact(sets[k][0], sc[k], b) for k in ("test14", "test31", "test_confuser")}
            per_seed.append(seed_res)
            print(f"[seed {seed}] done", flush=True)

        # Average across seeds
        agg = {}
        for tag in ("output_blend", "rmd_blend"):
            agg[tag] = {}
            for spl in ("test14", "test31", "test_confuser"):
                m0 = per_seed[0][tag][spl]
                avg = {
                    "windows_total": m0["windows_total"], "windows_violent": m0["windows_violent"],
                    "windows_normal": m0["windows_normal"], "events_total": m0["events_total"],
                    "normal_min": m0["normal_min"],
                    "auc_window": round(float(np.mean([s[tag][spl]["auc_window"] for s in per_seed])), 4),
                }
                for b in ("normal_q99", "normal_bound", "best_f1_cal", "attack_bound"):
                    avg[b] = {}
                    for k in m0[b]:
                        avg[b][k] = round(float(np.mean([s[tag][spl][b][k] for s in per_seed])), 4)
                agg[tag][spl] = avg
            print_summary(f"exp_relabel_v1:{tag} (mean {len(seeds)} seeds)", agg[tag])

        out_p = os.path.join(OUT_DIR, "bench_after.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump({"mean": agg, "per_seed": per_seed}, f, indent=1)
        print(f"Saved -> {out_p}")
    elif args.cmd == "deploy":
        deploy(sets, dev)


if __name__ == "__main__":
    main()
