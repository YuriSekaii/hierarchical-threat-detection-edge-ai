"""
Pass 2: Cross-check Pass-1 AI labels against existing Stage 2 models (`sim3` and `exp_segments_all`),
flag disagreements and AI-unsure events, and apply Pass-2 AI audit verdicts.

  python scripts/stage2_relabel_crosscheck.py scan [--device cuda:0]
  python scripts/stage2_relabel_crosscheck.py apply --audit results/stage2_relabel/pass2_audit.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "scripts"))

import train_stage2_sim as T  # noqa: E402
from stage2_relabel_sheets import load_manifest, load_skeleton  # noqa: E402

OUT_DIR = os.path.join(REPO_DIR, "results", "stage2_relabel")
INTERVALS_CSV = os.path.join(REPO_DIR, "data", "stage2_relabel", "intervals.csv")
DISAGREE_CSV = os.path.join(REPO_DIR, "data", "stage2_relabel", "disagreements_and_unsure.csv")
W = 50
STRIDE = 10


def load_intervals(path=INTERVALS_CSV):
    by_clip = {}
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
            if int(r["is_violent"]) == 1:
                by_clip.setdefault(r["clip_id"], []).append({
                    "event_idx": int(r["event_idx"]),
                    "hand_move_start": int(r["hand_move_start"]),
                    "clear_start": int(r["clear_start"]),
                    "violent_end": int(r["violent_end"]),
                    "action_class": r["action_class"],
                    "source_intent": r["source_intent"],
                    "confidence": r["confidence"],
                    "note": r["note"],
                })
    return rows, by_clip


def window_overlap_label(w_start, w_end, events):
    """Exact user rule: violent iff w_end >= clear_start and w_start <= violent_end."""
    best_ov = 0
    best_ev = None
    for ev in events:
        ov = min(w_end, ev["violent_end"]) - max(w_start, ev["clear_start"]) + 1
        if ov > 0:
            if ov > best_ov:
                best_ov = ov
                best_ev = ev
    return (1, best_ev) if best_ev is not None else (0, None)


def extract_windows(manifest, by_clip):
    meta = []
    Ws = []
    for entry in manifest:
        cid = entry["clip_id"]
        k = load_skeleton(entry)
        nf = min(entry["total_frames"], len(k))
        evs = by_clip.get(cid, [])
        if nf <= W:
            if (np.abs(k[:nf]).sum(-1) > 1e-3).sum() >= min(15, nf):
                w = np.zeros((W, 17, 2), np.float32)
                w[:nf] = T.live_prep(k[:nf])
                y, ev = window_overlap_label(0, nf - 1, evs)
                meta.append((cid, entry["dataset"], entry["split"], 0, nf - 1, y, ev["event_idx"] if ev else -1))
                Ws.append(w)
        else:
            starts = list(range(0, nf - W + 1, STRIDE))
            if starts[-1] != nf - W:
                starts.append(nf - W)
            for s in starts:
                if (np.abs(k[s:s + W]).sum(-1) > 1e-3).sum() >= 40:
                    y, ev = window_overlap_label(s, s + W - 1, evs)
                    meta.append((cid, entry["dataset"], entry["split"], s, s + W - 1, y, ev["event_idx"] if ev else -1))
                    Ws.append(T.live_prep(k[s:s + W]))
    return meta, np.stack(Ws).astype(np.float32)


@torch.no_grad()
def run_model(m, kind, Wn, dev, bs=128):
    logits, feats = [], []
    for i in range(0, len(Wn), bs):
        n, v = T.normalize_batch(torch.from_numpy(Wn[i:i + bs]).to(dev))
        l, f = m(T.model_input(kind, n, v), return_features=True)
        logits.append(l.float().reshape(-1).cpu())
        feats.append(f.float().cpu())
    return torch.cat(logits), torch.cat(feats)


def cmd_scan(args):
    dev = torch.device(args.device)
    manifest = load_manifest()
    rows, by_clip = load_intervals()
    meta, Wn = extract_windows(manifest, by_clip)
    print(f"[scan] {len(Wn)} valid windows across {len(manifest)} clips/takes (violent={sum(m[5] for m in meta)}, normal={sum(1-m[5] for m in meta)})", flush=True)

    # 1. sim3
    sim3_scores = []
    for name in ("old", "fixed", "mix"):
        m = T.build("t3").to(dev)
        m.load_state_dict(torch.load(os.path.join(REPO_DIR, "weights", f"stgcn_sim3_{name}.pth"), map_location=dev, weights_only=True))
        m.eval()
        ref = torch.load(os.path.join(REPO_DIR, "weights", f"reference_data_stgcn_sim3_{name}.pt"), map_location="cpu", weights_only=False)
        _, f = run_model(m, "t3", Wn, dev)
        sim3_scores.append(T.rmd(f, ref).numpy() - float(ref["optimal_threshold"]))
    sim3 = np.mean(sim3_scores, axis=0)

    # 2. exp_segments_all (output blend, calibrated on cal normal q99)
    cal_norm = np.array([m[2] == "cal" and m[5] == 0 for m in meta])
    seg_out_scores, seg_rmd_scores = [], []
    seg_dir = os.path.join(REPO_DIR, "results", "train_sim", "exp_segments_all")
    for kind in ("t3", "t1", "t2"):
        m = T.build(kind).to(dev)
        m.load_state_dict(torch.load(os.path.join(seg_dir, f"{kind}_s1.pth"), map_location=dev, weights_only=True))
        m.eval()
        ref = torch.load(os.path.join(seg_dir, f"{kind}_s1_ref.pt"), map_location="cpu", weights_only=False)
        l, f = run_model(m, kind, Wn, dev)
        lo = l.numpy()
        rm = T.rmd(f, ref).numpy()
        for store, vals in ((seg_out_scores, lo), (seg_rmd_scores, rm)):
            mu = vals[cal_norm].mean()
            sd = vals[cal_norm].std() + 1e-6
            store.append((vals - mu) / sd)
    seg_out = np.mean(seg_out_scores, axis=0)
    seg_thr = float(np.quantile(seg_out[cal_norm], 0.99))

    sim3_pred = (sim3 >= 0.0).astype(int)
    seg_pred = (seg_out >= seg_thr).astype(int)
    print(f"[scan] sim3 alarm rate: {sim3_pred.mean():.3f} | exp_segments_all (cal q99={seg_thr:.3f}) alarm rate: {seg_pred.mean():.3f}")

    # Group contiguous disagreements per clip_id
    by_c_win = {}
    for idx, m in enumerate(meta):
        by_c_win.setdefault(m[0], []).append((idx, m))

    flags = []
    # A) model_high_ai_normal: sim3 >= 0.0 OR seg_out >= seg_thr on AI normal windows
    for cid, win_list in sorted(by_c_win.items()):
        cur = None
        for idx, m in win_list:
            _, ds, spl, ws, we, y, _ = m
            if y == 0 and (sim3_pred[idx] == 1 or seg_pred[idx] == 1):
                both = bool(sim3_pred[idx] == 1 and seg_pred[idx] == 1)
                if cur is None or ws > cur["end_frame"] + 30:
                    if cur is not None:
                        flags.append(cur)
                    cur = {
                        "clip_id": cid, "dataset": ds, "split": spl,
                        "start_frame": ws, "end_frame": we,
                        "ai_label": 0, "model_pred": 1,
                        "sim3_score": float(sim3[idx]), "seg_all_score": float(seg_out[idx]),
                        "both_models": both,
                        "flag_type": "model_high_ai_normal", "ai_confidence": "high",
                        "event_idx": -1,
                        "reason": "both alarm on AI normal" if both else ("sim3 alarms on AI normal" if sim3_pred[idx] else "seg_all alarms on AI normal"),
                    }
                else:
                    cur["end_frame"] = max(cur["end_frame"], we)
                    cur["sim3_score"] = max(cur["sim3_score"], float(sim3[idx]))
                    cur["seg_all_score"] = max(cur["seg_all_score"], float(seg_out[idx]))
                    cur["both_models"] = cur["both_models"] or both
                    if cur["both_models"]:
                        cur["reason"] = "both alarm on AI normal"
        if cur is not None:
            flags.append(cur)

    # B) model_low_ai_violent & C) ai_unsure & D) normal_take_check
    norm_keys = (
        "001_floor_markers", "002_walk", "003_walk", "005_turn", "006_turn", "007_gesture", "008_gesture",
        "009_bend", "010_bend", "011_reach", "012_reach", "013_stretch", "014_stretch", "015_hand_to_head",
        "016_hand_to_head", "017_point", "018_point", "019_inspect", "020_inspect", "021_fidget", "022_fidget",
        "023_hurry", "024_hurry", "036_test_normal", "042_put_down", "043_hand_to_hand", "044_sit_stand",
        "045_idle", "046_arms_out", "047_hand_to_face",
    )
    manifest_map = {x["clip_id"]: x for x in manifest}
    for cid, evs in sorted(by_clip.items()):
        m_info = manifest_map[cid]
        win_list = by_c_win.get(cid, [])
        is_norm_take = any(k in cid for k in norm_keys)
        for ev in evs:
            ov_idx = [idx for idx, m in win_list if m[3] <= ev["violent_end"] and m[4] >= ev["clear_start"]]
            max_sim3 = float(max([sim3[i] for i in ov_idx], default=-99.0))
            max_seg = float(max([seg_out[i] for i in ov_idx], default=-99.0))
            sim3_hit = max_sim3 >= 0.0
            seg_hit = max_seg >= seg_thr
            is_pre3200_t31 = (cid == "2026-10-31__002_checkerboard_142846" and ev["clear_start"] < 3200)
            if ev["confidence"] == "unsure":
                flags.append({
                    "clip_id": cid, "dataset": m_info["dataset"], "split": m_info["split"],
                    "start_frame": ev["clear_start"], "end_frame": ev["violent_end"],
                    "ai_label": 1, "model_pred": 1 if (sim3_hit or seg_hit) else 0,
                    "sim3_score": max_sim3, "seg_all_score": max_seg,
                    "both_models": bool(sim3_hit and seg_hit),
                    "flag_type": "ai_unsure", "ai_confidence": "unsure",
                    "event_idx": ev["event_idx"],
                    "reason": f"AI unsure ({ev['action_class']}, {ev['source_intent']}): {ev['note'][:45]}",
                })
            elif not sim3_hit and not seg_hit:
                flags.append({
                    "clip_id": cid, "dataset": m_info["dataset"], "split": m_info["split"],
                    "start_frame": ev["clear_start"], "end_frame": ev["violent_end"],
                    "ai_label": 1, "model_pred": 0,
                    "sim3_score": max_sim3, "seg_all_score": max_seg,
                    "both_models": False,
                    "flag_type": "model_low_ai_violent", "ai_confidence": ev["confidence"],
                    "event_idx": ev["event_idx"],
                    "reason": f"both models miss AI violent ({ev['action_class']}, {ev['source_intent']})",
                })
            elif is_norm_take or is_pre3200_t31:
                flags.append({
                    "clip_id": cid, "dataset": m_info["dataset"], "split": m_info["split"],
                    "start_frame": ev["clear_start"], "end_frame": ev["violent_end"],
                    "ai_label": 1, "model_pred": 1,
                    "sim3_score": max_sim3, "seg_all_score": max_seg,
                    "both_models": bool(sim3_hit and seg_hit),
                    "flag_type": "normal_take_check", "ai_confidence": ev["confidence"],
                    "event_idx": ev["event_idx"],
                    "reason": f"normal-take / pre-3200 test31 check ({ev['action_class']}, {ev['source_intent']})",
                })

    # Assign flag_id and approx_start/approx_end for strip rendering
    for i, fl in enumerate(flags):
        fl["flag_id"] = f"flag_{i:04d}"
        fl["approx_start"] = fl["start_frame"]
        fl["approx_end"] = fl["end_frame"]

    from collections import Counter
    print("[scan] Flag counts by type:", Counter(f["flag_type"] for f in flags))
    print("[scan] Flag counts by split:", Counter(f["split"] for f in flags))
    print("[scan] model_high_ai_normal both_models:", sum(1 for f in flags if f["flag_type"] == "model_high_ai_normal" and f["both_models"]))

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "flags_for_audit.json"), "w", encoding="utf-8") as f:
        json.dump(flags, f, indent=1)
    np.savez(
        os.path.join(OUT_DIR, "crosscheck_summary.npz"),
        sim3=sim3, seg_out=seg_out, seg_thr=np.array([seg_thr]),
        y=np.array([m[5] for m in meta]),
        split=np.array([m[2] for m in meta]),
    )
    print(f"[scan] Saved {len(flags)} flags -> results/stage2_relabel/flags_for_audit.json")


def cmd_apply(args):
    flags = {f["flag_id"]: f for f in json.load(open(os.path.join(OUT_DIR, "flags_for_audit.json"), encoding="utf-8"))}
    audits = {a["flag_id"]: a for a in json.load(open(args.audit, encoding="utf-8"))["verdicts"]}
    rows, _ = load_intervals()

    # Track updates to intervals.csv
    new_events = []
    # Map (clip_id, event_idx) -> row dict
    row_map = {}
    normal_only = []
    for r in rows:
        if int(r["is_violent"]) == 1:
            row_map[(r["clip_id"], int(r["event_idx"]))] = dict(r)
        else:
            normal_only.append(dict(r))

    disagree_rows = []
    n_added, n_updated, n_removed = 0, 0, 0
    for fid, fl in sorted(flags.items()):
        au = audits.get(fid)
        verdict = au["verdict"] if au else "keep"
        note = au["note"] if au else fl["reason"]
        strip_p = f"results/stage2_relabel/flagged_strips/{fid}.jpg"

        if fl["flag_type"] == "model_high_ai_normal" and verdict == "add_violent":
            nf = next((int(r["total_frames"]) for r in rows if r["clip_id"] == fl["clip_id"]), 999999)
            c0 = max(0, min(nf - 1, int(au["clear_start"])))
            c1 = max(c0, min(nf - 1, int(au["violent_end"])))
            hm = max(0, min(c0, int(au.get("hand_move_start", c0))))
            new_events.append({
                "dataset": fl["dataset"], "clip_id": fl["clip_id"], "split": fl["split"],
                "total_frames": str(nf), "event_idx": "999",
                "hand_move_start": str(hm), "clear_start": str(c0), "violent_end": str(c1),
                "action_class": au.get("action_class", "combo"),
                "source_intent": au.get("source_intent", "violent_lookalike"),
                "is_violent": "1", "confidence": au.get("confidence", "high"),
                "model_agreement": "agree_after_fix", "note": f"Pass2 added: {note}",
            })
            n_added += 1
        elif fl["flag_type"] in ("model_low_ai_violent", "ai_unsure", "normal_take_check"):
            key = (fl["clip_id"], fl["event_idx"])
            if key in row_map:
                if verdict == "remove_violent":
                    row_map[key]["is_violent"] = "0"
                    n_removed += 1
                elif verdict == "adjust_bounds":
                    nf = int(row_map[key]["total_frames"])
                    c0 = max(0, min(nf - 1, int(au["clear_start"])))
                    c1 = max(c0, min(nf - 1, int(au["violent_end"])))
                    row_map[key]["clear_start"] = str(c0)
                    row_map[key]["violent_end"] = str(c1)
                    row_map[key]["hand_move_start"] = str(min(int(row_map[key]["hand_move_start"]), c0))
                    row_map[key]["confidence"] = au.get("confidence", row_map[key]["confidence"])
                    row_map[key]["note"] = f"Pass2 adjusted: {note}"
                    n_updated += 1
                elif verdict in ("keep_unsure", "keep"):
                    if verdict == "keep_unsure":
                        row_map[key]["confidence"] = "unsure"
                    elif au and au.get("confidence"):
                        row_map[key]["confidence"] = au["confidence"]

        # Record in disagreements_and_unsure.csv if still disagreement or unsure
        if verdict != "add_violent" or fl["ai_confidence"] == "unsure":
            disagree_rows.append([
                fid, fl["dataset"], fl["clip_id"], fl["split"],
                fl["start_frame"], fl["end_frame"], fl["ai_label"], fl["model_pred"],
                f"{fl['sim3_score']:.3f}", f"{fl['seg_all_score']:.3f}",
                fl["flag_type"], fl["ai_confidence"], verdict, strip_p, note,
            ])

    # Rebuild clean intervals.csv
    all_violent = [r for r in row_map.values() if int(r["is_violent"]) == 1] + new_events
    by_clip = {}
    for r in all_violent:
        by_clip.setdefault(r["clip_id"], []).append(r)

    manifest = load_manifest()
    cols = ["dataset", "clip_id", "split", "total_frames", "event_idx", "hand_move_start", "clear_start", "violent_end",
            "action_class", "source_intent", "is_violent", "confidence", "model_agreement", "note"]

    # Map model_agreement per (clip_id, event_idx)
    flag_by_ev = {(f["clip_id"], f["event_idx"]): f for f in flags.values() if f["event_idx"] >= 0}
    out_rows = []
    for m in manifest:
        cid = m["clip_id"]
        evs = sorted(by_clip.get(cid, []), key=lambda x: (int(x["clear_start"]), int(x["violent_end"])))
        if not evs:
            has_dis = any(f["clip_id"] == cid and f["flag_type"] == "model_high_ai_normal" for f in flags.values())
            out_rows.append([
                m["dataset"], cid, m["split"], m["total_frames"], -1,
                -1, -1, -1, "normal", "normal", 0, "high",
                "disagree" if has_dis else "agree", "no violent or violent-lookalike motion",
            ])
        else:
            for idx, r in enumerate(evs):
                fl = flag_by_ev.get((cid, int(r["event_idx"])))
                agr = r.get("model_agreement", "pending")
                if agr == "pending":
                    if fl and fl["flag_type"] == "model_low_ai_violent":
                        agr = "disagree_model_miss"
                    elif fl and fl["flag_type"] == "ai_unsure":
                        agr = "agree" if fl["model_pred"] == 1 else "disagree_model_miss"
                    else:
                        agr = "agree"
                out_rows.append([
                    r["dataset"], cid, r["split"], r["total_frames"], idx,
                    r["hand_move_start"], r["clear_start"], r["violent_end"],
                    r["action_class"], r["source_intent"], 1, r["confidence"], agr, r["note"],
                ])

    with open(INTERVALS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(out_rows)

    dcols = ["flag_id", "dataset", "clip_id", "split", "start_frame", "end_frame", "ai_label", "model_pred",
             "sim3_score", "seg_all_score", "flag_type", "ai_confidence", "audit_verdict", "strip_path", "note"]
    with open(DISAGREE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(dcols)
        w.writerows(disagree_rows)

    print(f"[apply] Updated {INTERVALS_CSV}: added={n_added}, adjusted={n_updated}, removed={n_removed}, total_rows={len(out_rows)}")
    print(f"[apply] Wrote {len(disagree_rows)} rows -> {DISAGREE_CSV}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "apply"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--audit", default=os.path.join(OUT_DIR, "pass2_audit.json"))
    args = ap.parse_args()
    if args.cmd == "scan":
        cmd_scan(args)
    else:
        cmd_apply(args)


if __name__ == "__main__":
    main()
