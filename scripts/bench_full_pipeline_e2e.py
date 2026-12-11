"""
Full raw-video end-to-end benchmark of the Hierarchical Edge-AI Pipeline:
Stage 1 (TRT) -> WeaponMotionGate -> Stage 2a Pose + ByteTrack (TRT) -> weapon_in_hand -> Stage 2b relabel_v1 (TRT).

Usage:
  python scripts/bench_full_pipeline_e2e.py --selftest
  python scripts/bench_full_pipeline_e2e.py --device cuda:0 --backend tensorrt --out results/e2e_benchmark/e2e_relabel_v1_trt.json
"""
import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "scripts"))

from src.stage1_detector import STAGE1_DEFAULT_CONF, Stage1WeaponDetector
from src.stage2a_pose_tracker import Stage2aPoseTracker
from src.stage2b_staircase import Stage2bStaircaseEngine
from src.weapon_gate import WeaponMotionGate, _valid, weapon_in_hand, wrist_to_box_distance
from stage2_relabel_sheets import load_manifest, load_skeleton

INTERVALS_CSV = os.path.join(REPO_DIR, "data", "stage2_relabel", "intervals.csv")

W = 50
STRIDE = 10
S1_SCAN_STRIDE = 10  # 3.0 FPS at 30 FPS
FPS = 30.0
ACTIVE_WINDOW_S = 3.0
COLD_START_MISSING_THRESHOLD = 15  # matches ProductionHierarchicalPipeline (clip_stride + 5)


def crop_4_3(frame: np.ndarray) -> np.ndarray:
    """Matches ProductionHierarchicalPipeline.apply_aspect_ratio(frame) for 4:3."""
    h, w = frame.shape[:2]
    target_w = int(h * 4.0 / 3.0)
    if target_w < w:
        ox = (w - target_w) // 2
        return frame[:, ox : ox + target_w]
    if target_w > w:
        target_h = int(w * 3.0 / 4.0)
        oy = (h - target_h) // 2
        return frame[oy : oy + target_h, :]
    return frame


def gate_weapon_detection(
    gate: WeaponMotionGate,
    frame_idx: int,
    t: float,
    box: Sequence[float],
    was_inactive: bool,
) -> Tuple[str, Optional[float], bool]:
    """Exact copy of ProductionHierarchicalPipeline._gate_weapon_detection."""
    verdict, move = gate.classify(frame_idx, t, box)
    if verdict == "moving":
        return verdict, move, True
    if verdict in ("still", "first", "unconfirmed"):
        return verdict, move, (not was_inactive)
    return verdict, move, False


def _interpolate_missing_skeletons(
    skel_cache: Dict[int, np.ndarray],
    w_start: int,
    w_end: int,
    missing_frames: List[int],
) -> None:
    """Exact neighbor-interpolation fallback from ProductionHierarchicalPipeline._populate_window_skeletons."""
    for f in missing_frames:
        if f in skel_cache:
            continue
        prev_k = skel_cache.get(f - 1) if f - 1 >= w_start else None
        next_k = skel_cache.get(f + 1) if f + 1 <= w_end else None
        if prev_k is not None and next_k is not None:
            if np.any(prev_k) and np.any(next_k):
                skel_cache[f] = (0.5 * (prev_k + next_k)).astype(np.float32)
            elif np.any(prev_k):
                skel_cache[f] = prev_k.copy()
            else:
                skel_cache[f] = next_k.copy()
        elif prev_k is not None:
            skel_cache[f] = prev_k.copy()
        else:
            skel_cache[f] = np.zeros((17, 2), dtype=np.float32)


def _reset_tracker_state(stage2a_tracker: Stage2aPoseTracker) -> None:
    stage2a_tracker.reset_tracking()
    pose_m = getattr(stage2a_tracker, "_pose_model", None)
    pred = getattr(pose_m, "predictor", None) if pose_m is not None else None
    if pred is not None and getattr(pred, "trackers", None):
        for tr in pred.trackers:
            tr.reset()


def _offline_s1_fp_attr(
    has_knife: bool,
    box: Sequence[float],
    offline_kpts: Optional[np.ndarray],
    frame_idx: int,
) -> str:
    """Read-only post-hoc attribution for Stage 1 detections (never fed to pipeline)."""
    if not has_knife:
        return "no_knife_take"
    if offline_kpts is None or frame_idx >= len(offline_kpts):
        return "unknown"
    k = offline_kpts[frame_idx]
    if not _valid(k):
        return "no_person"
    d = wrist_to_box_distance(k, box)
    if d is None:
        return "unknown"
    return "far_from_hand" if d > 0.5 else "on_hand"


def replay_video_e2e(
    video_path: str,
    stage1: Stage1WeaponDetector,
    stage2a: Stage2aPoseTracker,
    stage2b: Stage2bStaircaseEngine,
    has_knife: bool,
    offline_kpts: Optional[np.ndarray] = None,
    fps: float = FPS,
    arm_hits: int = 3,
    max_move: float = 6.0,
    pose_stride: int = 1,
) -> Dict[str, Any]:
    """Deterministically replays one raw video through the full production pipeline."""
    gate = WeaponMotionGate(min_move=0.15, max_move=max_move, arm_hits=arm_hits, static_hits=3, max_gap_s=1.5)
    _reset_tracker_state(stage2a)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    weapon_active_until = -1.0
    was_active = False
    last_analyzed_idx = 0
    frame_ring: Dict[int, np.ndarray] = {}
    skel_cache: Dict[int, np.ndarray] = {}

    s1_scans: List[Dict[str, Any]] = []
    s1_dets: List[Dict[str, Any]] = []
    clips: List[Dict[str, Any]] = []
    s1_ms_list: List[float] = []
    s2a_ms_list: List[float] = []
    s2b_ms_list: List[float] = []

    frame_idx = 0
    while True:
        ok, raw = cap.read()
        if not ok or raw is None:
            break
        frame = crop_4_3(raw)
        t = frame_idx / fps

        frame_ring[frame_idx] = frame
        if frame_idx >= 120:
            frame_ring.pop(frame_idx - 120, None)
        if frame_idx >= 200:
            skel_cache.pop(frame_idx - 200, None)

        # 1. Stage 1 scan at 3.0 FPS (every 10th frame)
        if frame_idx % S1_SCAN_STRIDE == 0:
            det_res = stage1.predict(frame, imgsz=(384, 640))
            s1_ms_list.append(float(det_res["latency_ms"]))
            s1_scans.append({
                "frame_idx": frame_idx,
                "has_threat": bool(det_res["has_threat"]),
                "best_score": float(det_res["scores"][0]) if det_res["scores"] else 0.0,
                "was_active": t < weapon_active_until,
            })

            if det_res["has_threat"]:
                was_inactive = t >= weapon_active_until
                verdict, move, accepted = gate_weapon_detection(
                    gate, frame_idx, t, det_res["best_box"], was_inactive
                )
                fp_attr = _offline_s1_fp_attr(has_knife, det_res["best_box"], offline_kpts, frame_idx)
                s1_dets.append({
                    "frame_idx": frame_idx,
                    "t": round(t, 4),
                    "box": [round(float(v), 2) for v in det_res["best_box"]],
                    "score": round(float(det_res["scores"][0]), 4),
                    "verdict": verdict,
                    "move": round(float(move), 4) if move is not None else None,
                    "was_inactive": was_inactive,
                    "accepted": accepted,
                    "armed_new_episode": bool(accepted and was_inactive),
                    "fp_attr": fp_attr,
                })
                if accepted:
                    weapon_active_until = t + ACTIVE_WINDOW_S
                    stage2a.update_weapon_anchor(det_res["best_box"])
                    if was_inactive:
                        last_analyzed_idx = max(0, frame_idx - W + 1)

        # 2. Active -> idle transition
        if t >= weapon_active_until:
            if was_active:
                _reset_tracker_state(stage2a)
                was_active = False
            frame_idx += 1
            continue

        # 3. Stage 2a -> Hand Gate -> Stage 2b sliding window audit
        was_active = True
        while frame_idx >= last_analyzed_idx + W - 1:
            w_start = last_analyzed_idx
            w_end = w_start + W - 1
            last_analyzed_idx = w_start + STRIDE

            missing = [f for f in range(w_start, w_end + 1) if f not in skel_cache]
            if missing:
                eff_stride = max(int(pose_stride), 2 if len(missing) > COLD_START_MISSING_THRESHOLD else 1)
                if eff_stride > 1:
                    key_frames = sorted(set(missing[::eff_stride]) | {missing[0], missing[-1]})
                else:
                    key_frames = missing

                for f in key_frames:
                    img = frame_ring.get(f)
                    if img is not None:
                        t2a = time.perf_counter()
                        kpts, _, _ = stage2a.extract_actor_pose(img)
                        s2a_ms_list.append((time.perf_counter() - t2a) * 1000.0)
                        skel_cache[f] = kpts
                    else:
                        skel_cache[f] = np.zeros((17, 2), dtype=np.float32)

                if eff_stride > 1:
                    _interpolate_missing_skeletons(skel_cache, w_start, w_end, missing)

            dets = gate.detections_between(w_start, w_end)
            kpts_map = {f: skel_cache[f] for f in range(w_start, w_end + 1)}
            hand_verdict, hand_dist, hand_n = weapon_in_hand(kpts_map, dets, max_dist=0.5)

            raw_seq = np.array([skel_cache[f] for f in range(w_start, w_end + 1)], dtype=np.float32)
            _, graph_tensor = stage2a.preprocess_sliding_window(raw_seq)

            if hand_verdict in ("far", "no_person"):
                # Counterfactual diagnostic only; pipeline drops this clip before Stage 2b
                cf_res = stage2b.evaluate_clip(graph_tensor)
                clips.append({
                    "w_start": w_start,
                    "w_end": w_end,
                    "hand_verdict": hand_verdict,
                    "hand_dist": round(float(hand_dist), 4) if hand_dist is not None else None,
                    "hand_n": int(hand_n),
                    "passed_hand_gate": False,
                    "final_is_threat": False,
                    "confidence": 0.0,
                    "counterfactual_is_threat": bool(cf_res["is_threat"]),
                    "counterfactual_conf": round(float(cf_res["confidence"]), 4),
                    "stage2b_ms": 0.0,
                })
            else:
                res = stage2b.evaluate_clip(graph_tensor)
                s2b_ms_list.append(float(res["total_cascade_ms"]))
                clips.append({
                    "w_start": w_start,
                    "w_end": w_end,
                    "hand_verdict": hand_verdict,
                    "hand_dist": round(float(hand_dist), 4) if hand_dist is not None else None,
                    "hand_n": int(hand_n),
                    "passed_hand_gate": True,
                    "final_is_threat": bool(res["is_threat"]),
                    "confidence": round(float(res["confidence"]), 4),
                    "counterfactual_is_threat": bool(res["is_threat"]),
                    "counterfactual_conf": round(float(res["confidence"]), 4),
                    "stage2b_ms": round(float(res["total_cascade_ms"]), 3),
                })

        frame_idx += 1

    cap.release()
    return {
        "total_frames": frame_idx,
        "duration_s": round(frame_idx / fps, 2),
        "s1_scans": s1_scans,
        "s1_dets": s1_dets,
        "clips": clips,
        "s1_ms": s1_ms_list,
        "s2a_ms": s2a_ms_list,
        "s2b_ms": s2b_ms_list,
    }


def _overlaps(a0: int, a1: int, b0: int, b1: int) -> bool:
    return a1 >= b0 and a0 <= b1


def _merge_false_detect_episodes(fd_clips: List[Dict[str, Any]], max_gap: int = 30) -> int:
    if not fd_clips:
        return 0
    eps = 1
    prev_s = fd_clips[0]["w_start"]
    for c in fd_clips[1:]:
        if c["w_start"] - prev_s > max_gap:
            eps += 1
        prev_s = c["w_start"]
    return eps


def score_take_e2e(
    take_rec: Dict[str, Any],
    events: List[Dict[str, Any]],
    has_knife: bool,
    near_tol: int = 30,
) -> Dict[str, Any]:
    """Applies exact user-specified event-catch, gate-discard, and false-detect rules."""
    s1_scans = take_rec["s1_scans"]
    s1_dets = take_rec["s1_dets"]
    clips = take_rec["clips"]
    total_frames = take_rec["total_frames"]

    # 1. Stage 1 -> Stage 2a Gate stats
    discarded_s1 = [d for d in s1_dets if not d["accepted"]]
    s1_disc_verdict = {
        "static": sum(1 for d in discarded_s1 if d["verdict"] == "static"),
        "first_idle": sum(1 for d in discarded_s1 if d["verdict"] == "first"),
        "still_idle": sum(1 for d in discarded_s1 if d["verdict"] == "still"),
        "unconfirmed_idle": sum(1 for d in discarded_s1 if d["verdict"] == "unconfirmed"),
    }
    if has_knife:
        s1_fp_disc = sum(1 for d in discarded_s1 if d["fp_attr"] in ("no_person", "far_from_hand"))
        s1_onhand_disc = sum(1 for d in discarded_s1 if d["fp_attr"] == "on_hand")
        s1_unk_disc = len(discarded_s1) - s1_fp_disc - s1_onhand_disc
    else:
        s1_fp_disc = len(discarded_s1)
        s1_onhand_disc = 0
        s1_unk_disc = 0

    episodes_armed = sum(1 for d in s1_dets if d["armed_new_episode"])
    episodes_blocked = sum(1 for d in discarded_s1 if d["was_inactive"])

    # 2. Stage 2a -> Stage 2b Gate stats
    clips_2a = len(clips)
    passed_2b = [c for c in clips if c["passed_hand_gate"]]
    disc_2b = [c for c in clips if not c["passed_hand_gate"]]
    disc_far = sum(1 for c in disc_2b if c["hand_verdict"] == "far")
    disc_no_person = sum(1 for c in disc_2b if c["hand_verdict"] == "no_person")

    def clip_is_violent_gt(c: Dict[str, Any]) -> bool:
        return has_knife and any(_overlaps(c["w_start"], c["w_end"], e["clear_start"], e["violent_end"]) for e in events)

    hg_viol_disc = sum(1 for c in disc_2b if clip_is_violent_gt(c))
    hg_fp_disc = len(disc_2b) - hg_viol_disc
    hg_alarms_prevented = sum(1 for c in disc_2b if (not clip_is_violent_gt(c)) and c["counterfactual_is_threat"])

    final_violent_clips = [c for c in clips if c["final_is_threat"]]

    # 3. Event-level catch, failure attribution & S1 delay
    ev_results = []
    delay_counts = {
        "already_armed_at_onset": 0,
        "recovered_1_to_3_scans": 0,
        "recovered_4plus_scans": 0,
        "covered_by_lookback_or_near": 0,
        "s1_or_gate_missed": 0,
    }
    if has_knife:
        for ev in events:
            c0, c1 = ev["clear_start"], ev["violent_end"]
            in_series = [c for c in final_violent_clips if _overlaps(c["w_start"], c["w_end"], c0, c1)]
            near_series = [
                c for c in final_violent_clips
                if (not _overlaps(c["w_start"], c["w_end"], c0, c1))
                and _overlaps(c["w_start"], c["w_end"], c0 - near_tol, c1 + near_tol)
            ]
            if in_series:
                status, cause = "caught_in_series", None
            elif near_series:
                status, cause = "caught_near_series", None
            else:
                status = "missed"
                near_2b = [c for c in passed_2b if _overlaps(c["w_start"], c["w_end"], c0 - near_tol, c1 + near_tol)]
                near_2a = [c for c in clips if _overlaps(c["w_start"], c["w_end"], c0 - near_tol, c1 + near_tol)]
                raw_s1_near = [d for d in s1_dets if (c0 - 90) <= d["frame_idx"] <= (c1 + W - 1 + near_tol)]
                if near_2b:
                    cause = "missed_at_stage2b"
                elif near_2a:
                    cause = "missed_at_hand_gate"
                elif raw_s1_near:
                    cause = "missed_at_static_gate"
                else:
                    cause = "missed_at_stage1"

            # Stage 1 scan delay inside [c0, c1]
            scans_in = [s for s in s1_scans if c0 <= s["frame_idx"] <= c1]
            reached_2a_near = any(_overlaps(c["w_start"], c["w_end"], c0 - near_tol, c1 + near_tol) for c in clips)
            if not reached_2a_near:
                delay_cat = "s1_or_gate_missed"
            elif scans_in and scans_in[0]["was_active"]:
                delay_cat = "already_armed_at_onset"
            else:
                first_hit = next((i for i, s in enumerate(scans_in) if s["has_threat"]), None)
                if first_hit is None:
                    delay_cat = "covered_by_lookback_or_near"
                elif first_hit == 0:
                    delay_cat = "already_armed_at_onset"
                elif first_hit <= 3:
                    delay_cat = "recovered_1_to_3_scans"
                else:
                    delay_cat = "recovered_4plus_scans"
            delay_counts[delay_cat] += 1

            ev_results.append({
                "event_idx": ev["event_idx"],
                "clear_start": c0,
                "violent_end": c1,
                "source_intent": ev["source_intent"],
                "action_class": ev["action_class"],
                "status": status,
                "miss_cause": cause,
                "delay_cat": delay_cat,
            })

        fd_clips = [
            c for c in final_violent_clips
            if not any(_overlaps(c["w_start"], c["w_end"], e["clear_start"] - near_tol, e["violent_end"] + near_tol) for e in events)
        ]
        # Normal frames = frames outside [c0 - near_tol, c1 + near_tol] of all events
        viol_mask = np.zeros(max(total_frames, 1), dtype=bool)
        for ev in events:
            a = max(0, ev["clear_start"] - near_tol)
            b = min(total_frames - 1, ev["violent_end"] + near_tol)
            if a <= b:
                viol_mask[a : b + 1] = True
        normal_frames = int((~viol_mask).sum())
    else:
        fd_clips = list(final_violent_clips)
        normal_frames = total_frames

    fd_episodes = _merge_false_detect_episodes(fd_clips, max_gap=30)
    normal_min = normal_frames / (FPS * 60.0)

    return {
        "s1_scans": len(s1_scans),
        "s1_dets_total": len(s1_dets),
        "s1_accepted": len(s1_dets) - len(discarded_s1),
        "s1_discarded_total": len(discarded_s1),
        "s1_disc_verdict": s1_disc_verdict,
        "s1_fp_discarded_before_2a": s1_fp_disc,
        "s1_onhand_discarded_before_2a": s1_onhand_disc,
        "s1_unk_discarded_before_2a": s1_unk_disc,
        "s1_episodes_armed": episodes_armed,
        "s1_episodes_blocked_by_static_gate": episodes_blocked,
        "clips_reached_2a": clips_2a,
        "clips_passed_to_2b": len(passed_2b),
        "clips_discarded_before_2b": len(disc_2b),
        "hand_gate_discard_far": disc_far,
        "hand_gate_discard_no_person": disc_no_person,
        "hand_gate_fp_clips_discarded": hg_fp_disc,
        "hand_gate_violent_clips_discarded": hg_viol_disc,
        "hand_gate_alarms_prevented": hg_alarms_prevented,
        "final_violent_clips": len(final_violent_clips),
        "events_total": len(ev_results),
        "events_caught_in_series": sum(1 for r in ev_results if r["status"] == "caught_in_series"),
        "events_caught_near_series": sum(1 for r in ev_results if r["status"] == "caught_near_series"),
        "events_missed": sum(1 for r in ev_results if r["status"] == "missed"),
        "miss_causes": {
            k: sum(1 for r in ev_results if r["miss_cause"] == k)
            for k in ("missed_at_stage1", "missed_at_static_gate", "missed_at_hand_gate", "missed_at_stage2b")
        },
        "by_intent": {
            intent: {
                "total": sum(1 for r in ev_results if r["source_intent"] == intent),
                "caught": sum(1 for r in ev_results if r["source_intent"] == intent and r["status"] != "missed"),
            }
            for intent in sorted({r["source_intent"] for r in ev_results})
        },
        "delay_counts": delay_counts,
        "false_detect_clips": len(fd_clips),
        "false_detect_episodes": fd_episodes,
        "normal_min": normal_min,
        "event_details": ev_results,
    }


def aggregate_scores(take_scores: List[Dict[str, Any]], latencies: List[Dict[str, Any]], has_knife: bool) -> Dict[str, Any]:
    agg: Dict[str, Any] = {
        "takes": len(take_scores),
        "total_frames": sum(x["total_frames"] for x in latencies),
        "duration_min": round(sum(x["duration_s"] for x in latencies) / 60.0, 2),
        "normal_min": round(sum(s["normal_min"] for s in take_scores), 2),
    }
    scalar_keys = [
        "s1_scans", "s1_dets_total", "s1_accepted", "s1_discarded_total",
        "s1_fp_discarded_before_2a", "s1_onhand_discarded_before_2a", "s1_unk_discarded_before_2a",
        "s1_episodes_armed", "s1_episodes_blocked_by_static_gate",
        "clips_reached_2a", "clips_passed_to_2b", "clips_discarded_before_2b",
        "hand_gate_discard_far", "hand_gate_discard_no_person",
        "hand_gate_fp_clips_discarded", "hand_gate_violent_clips_discarded", "hand_gate_alarms_prevented",
        "final_violent_clips", "events_total", "events_caught_in_series", "events_caught_near_series",
        "events_missed", "false_detect_clips", "false_detect_episodes",
    ]
    for k in scalar_keys:
        agg[k] = sum(s[k] for s in take_scores)

    agg["s1_disc_verdict"] = {
        k: sum(s["s1_disc_verdict"][k] for s in take_scores)
        for k in ("static", "first_idle", "still_idle", "unconfirmed_idle")
    }
    agg["miss_causes"] = {
        k: sum(s["miss_causes"][k] for s in take_scores)
        for k in ("missed_at_stage1", "missed_at_static_gate", "missed_at_hand_gate", "missed_at_stage2b")
    }
    agg["delay_counts"] = {
        k: sum(s["delay_counts"][k] for s in take_scores)
        for k in ("already_armed_at_onset", "recovered_1_to_3_scans", "recovered_4plus_scans", "covered_by_lookback_or_near", "s1_or_gate_missed")
    }

    intents: Dict[str, Dict[str, int]] = {}
    for s in take_scores:
        for intent, v in s["by_intent"].items():
            cur = intents.setdefault(intent, {"total": 0, "caught": 0})
            cur["total"] += v["total"]
            cur["caught"] += v["caught"]
    agg["by_intent"] = intents

    ev_tot = agg["events_total"]
    ev_caught = agg["events_caught_in_series"] + agg["events_caught_near_series"]
    agg["events_caught_total"] = ev_caught
    agg["event_catch_rate"] = round(ev_caught / ev_tot, 4) if ev_tot else None
    agg["fa_episodes_per_min"] = round(agg["false_detect_episodes"] / max(agg["normal_min"], 1e-9), 2)
    if not has_knife:
        agg["clean_takes_zero_fa"] = sum(1 for s in take_scores if s["false_detect_clips"] == 0)

    s1_all = [ms for x in latencies for ms in x["s1_ms"]]
    s2a_all = [ms for x in latencies for ms in x["s2a_ms"]]
    s2b_all = [ms for x in latencies for ms in x["s2b_ms"]]

    def _stats(arr: List[float]) -> Dict[str, Any]:
        if not arr:
            return {"n": 0, "median_ms": None, "p95_ms": None}
        a = np.array(arr, dtype=np.float64)
        return {"n": int(len(a)), "median_ms": round(float(np.median(a)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2)}

    agg["latency"] = {"stage1_scan": _stats(s1_all), "stage2a_frame": _stats(s2a_all), "stage2b_clip": _stats(s2b_all)}
    return agg


def run_selftest() -> None:
    # 1a. 3-hit arming & active extension
    g = WeaponMotionGate(min_move=0.15, max_move=6.0, arm_hits=3, static_hits=3, max_gap_s=1.5)
    b0 = [100, 100, 150, 150]
    b1 = [130, 100, 180, 150]
    b2 = [165, 100, 215, 150]
    b_same = [166, 101, 216, 151]
    assert gate_weapon_detection(g, 0, 0.0, b0, True) == ("first", None, False)
    assert gate_weapon_detection(g, 10, 0.33, b1, True)[0::2] == ("unconfirmed", False)
    assert gate_weapon_detection(g, 20, 0.66, b2, True)[0::2] == ("moving", True)
    assert gate_weapon_detection(g, 30, 1.0, b_same, False)[0::2] == ("still", True)
    assert gate_weapon_detection(g, 40, 1.33, b_same, False)[0::2] == ("static", False)

    # 1b. Static -> moving transition once track has >= 3 hits
    g2 = WeaponMotionGate(min_move=0.15, max_move=6.0, arm_hits=3, static_hits=3, max_gap_s=1.5)
    assert gate_weapon_detection(g2, 0, 0.0, b0, True) == ("first", None, False)
    assert gate_weapon_detection(g2, 10, 0.33, [101, 101, 151, 151], True)[0::2] == ("still", False)
    assert gate_weapon_detection(g2, 20, 0.66, [101, 101, 151, 151], True)[0::2] == ("static", False)
    assert gate_weapon_detection(g2, 30, 1.0, b1, True)[0::2] == ("moving", True)

    # 1c. Distant unrelated flicker (> max_move) starts new track and never breaks static streak
    g3 = WeaponMotionGate(min_move=0.15, max_move=6.0, arm_hits=3, static_hits=3, max_gap_s=1.5)
    left = [100, 100, 150, 150]
    right = [1500, 800, 1550, 850]
    assert gate_weapon_detection(g3, 0, 0.0, left, True)[0::2] == ("first", False)
    assert gate_weapon_detection(g3, 10, 0.33, right, True)[0::2] == ("first", False)
    assert gate_weapon_detection(g3, 20, 0.66, left, True)[0::2] == ("still", False)
    assert gate_weapon_detection(g3, 30, 1.0, right, True)[0::2] == ("still", False)
    assert gate_weapon_detection(g3, 40, 1.33, left, True)[0::2] == ("static", False)
    assert gate_weapon_detection(g3, 50, 1.66, right, True)[0::2] == ("static", False)

    # 2. Hand gate checks
    k_valid = np.zeros((17, 2), dtype=np.float32)
    k_valid[5], k_valid[6] = [100, 100], [140, 100]
    k_valid[11], k_valid[12] = [100, 200], [140, 200]
    k_valid[9], k_valid[10] = [100, 150], [145, 150]
    assert weapon_in_hand({10: k_valid}, [(10, [140, 140, 160, 160], "moving")], 0.5)[0] == "in_hand"
    assert weapon_in_hand({10: k_valid}, [(10, [400, 400, 450, 450], "moving")], 0.5)[0] == "far"
    assert weapon_in_hand({10: np.zeros((17, 2), np.float32)}, [(10, [140, 140, 160, 160], "moving")], 0.5)[0] == "no_person"
    assert weapon_in_hand({10: k_valid}, [], 0.5)[0] == "unknown"

    # 3. Event catch, 4-stage miss attribution & false detect checks
    events = [
        {"event_idx": 0, "clear_start": 100, "violent_end": 130, "source_intent": "knife_attack", "action_class": "thrust"},
        {"event_idx": 1, "clear_start": 300, "violent_end": 330, "source_intent": "knife_attack", "action_class": "stab"},
        {"event_idx": 2, "clear_start": 500, "violent_end": 530, "source_intent": "knife_attack", "action_class": "cut_down"},
        {"event_idx": 3, "clear_start": 700, "violent_end": 730, "source_intent": "knife_attack", "action_class": "thrust"},
        {"event_idx": 4, "clear_start": 900, "violent_end": 930, "source_intent": "knife_attack", "action_class": "thrust"},
        {"event_idx": 5, "clear_start": 1100, "violent_end": 1130, "source_intent": "knife_attack", "action_class": "thrust"},
    ]
    rec = {
        "total_frames": 1300,
        "s1_scans": [],
        "s1_dets": [
            {"frame_idx": 710, "accepted": False, "verdict": "first", "was_inactive": True, "armed_new_episode": False, "fp_attr": "on_hand"},
        ],
        "clips": [
            # Ev 0: caught in series
            {"w_start": 80, "w_end": 129, "hand_verdict": "in_hand", "passed_hand_gate": True, "final_is_threat": True, "counterfactual_is_threat": True},
            # Ev 1: caught near series (w_end=290 is within 30 of c0=300)
            {"w_start": 241, "w_end": 290, "hand_verdict": "in_hand", "passed_hand_gate": True, "final_is_threat": True, "counterfactual_is_threat": True},
            # Ev 2: reached Stage 2b, cleared -> missed_at_stage2b
            {"w_start": 490, "w_end": 539, "hand_verdict": "in_hand", "passed_hand_gate": True, "final_is_threat": False, "counterfactual_is_threat": False},
            # Ev 4: reached Stage 2a, dropped by hand gate -> missed_at_hand_gate
            {"w_start": 890, "w_end": 939, "hand_verdict": "far", "passed_hand_gate": False, "final_is_threat": False, "counterfactual_is_threat": True},
            # Normal false detect outside +-30 of any event (e.g. w_start=1200)
            {"w_start": 1200, "w_end": 1249, "hand_verdict": "in_hand", "passed_hand_gate": True, "final_is_threat": True, "counterfactual_is_threat": True},
        ],
    }
    sc = score_take_e2e(rec, events, has_knife=True, near_tol=30)
    assert sc["events_caught_in_series"] == 1
    assert sc["events_caught_near_series"] == 1
    assert sc["events_missed"] == 4
    assert sc["miss_causes"] == {
        "missed_at_stage1": 1,       # Ev 5
        "missed_at_static_gate": 1,  # Ev 3
        "missed_at_hand_gate": 1,    # Ev 4
        "missed_at_stage2b": 1,      # Ev 2
    }, sc["miss_causes"]
    assert sc["false_detect_clips"] == 1
    assert sc["false_detect_episodes"] == 1

    # Confuser take: any violent clip is a false detect even if overlapping an event
    sc_conf = score_take_e2e(rec, events, has_knife=False, near_tol=30)
    assert sc_conf["false_detect_clips"] == 3
    assert sc_conf["false_detect_episodes"] == 3
    print("selftest ok: gates, event catch, 4-stage attribution, and false-detect rules verified")


def load_intervals_by_clip(path: str = INTERVALS_CSV) -> Dict[str, List[Dict[str, Any]]]:
    by_clip: Dict[str, List[Dict[str, Any]]] = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_violent"]) == 1:
                by_clip.setdefault(r["clip_id"], []).append({
                    "event_idx": int(r["event_idx"]),
                    "hand_move_start": int(r["hand_move_start"]),
                    "clear_start": int(r["clear_start"]),
                    "violent_end": int(r["violent_end"]),
                    "action_class": r["action_class"],
                    "source_intent": r["source_intent"],
                })
    return by_clip


def run_benchmark(
    device: str,
    backend: str,
    out_path: str,
    arm_hits: int = 3,
    max_move: float = 6.0,
    stage1_weights: Optional[str] = None,
    stage2a_weights: Optional[str] = None,
    pose_stride: int = 1,
    stage1_conf: float = STAGE1_DEFAULT_CONF,
) -> None:
    manifest = load_manifest()
    by_clip = load_intervals_by_clip(INTERVALS_CSV)

    target_entries = [
        e for e in manifest
        if e["split"] in ("test14", "test31", "test_confuser")
        or e["clip_id"] == "2026-11-14__042_put_down_table_141355"
    ]

    stage1 = Stage1WeaponDetector(weights_path=stage1_weights, conf_threshold=stage1_conf, device=device, imgsz=(384, 640), backend=backend)
    stage2a = Stage2aPoseTracker(weights_path=stage2a_weights, device=device, imgsz=(384, 640), backend=backend)
    stage2b = Stage2bStaircaseEngine(device=torch.device(device), backend=backend)

    raw_takes: List[Dict[str, Any]] = []
    for idx, entry in enumerate(target_entries, 1):
        cid = entry["clip_id"]
        spl = entry["split"]
        group = "stress_put_down_table" if cid == "2026-11-14__042_put_down_table_141355" else spl
        has_knife = spl != "test_confuser"
        vpath = os.path.join(REPO_DIR, entry["video_path"])
        off_kpts = load_skeleton(entry) if entry.get("skeleton_path") else None

        t0 = time.perf_counter()
        rec = replay_video_e2e(
            vpath, stage1, stage2a, stage2b, has_knife=has_knife,
            offline_kpts=off_kpts, arm_hits=arm_hits, max_move=max_move, pose_stride=pose_stride,
        )
        dt = time.perf_counter() - t0
        events = by_clip.get(cid, [])
        sc30 = score_take_e2e(rec, events, has_knife=has_knife, near_tol=30)

        print(
            f"[{idx:2d}/{len(target_entries)}] {group:22s} | {cid:42s} | "
            f"f={rec['total_frames']:4d} ({dt:4.1f}s) | S1={sc30['s1_dets_total']:3d}(disc={sc30['s1_discarded_total']:3d}) | "
            f"2a={sc30['clips_reached_2a']:3d}->2b={sc30['clips_passed_to_2b']:3d} | "
            f"Ev={sc30['events_caught_in_series']+sc30['events_caught_near_series']:2d}/{sc30['events_total']:2d} | "
            f"FD={sc30['false_detect_clips']:2d}({sc30['false_detect_episodes']}ep)",
            flush=True,
        )
        raw_takes.append({
            "clip_id": cid,
            "split": spl,
            "group": group,
            "has_knife": has_knife,
            "events": events,
            "rec": rec,
        })

    # Group definitions (kept clean: stress_put_down_table never mixed into clean test totals)
    groups = {
        "test14_attacks": [x for x in raw_takes if x["group"] == "test14" and "036_test_normal" not in x["clip_id"]],
        "test14_normal_mixed": [x for x in raw_takes if x["group"] == "test14" and "036_test_normal" in x["clip_id"]],
        "test14": [x for x in raw_takes if x["group"] == "test14"],
        "test31": [x for x in raw_takes if x["group"] == "test31"],
        "test_confuser": [x for x in raw_takes if x["group"] == "test_confuser"],
        "stress_put_down_table": [x for x in raw_takes if x["group"] == "stress_put_down_table"],
    }

    summaries_by_tol = {}
    for tol in (30, 15, 0):
        summaries_by_tol[f"tol_{tol}"] = {
            gname: aggregate_scores(
                [score_take_e2e(x["rec"], x["events"], x["has_knife"], near_tol=tol) for x in gitems],
                [x["rec"] for x in gitems],
                has_knife=(gname != "test_confuser"),
            )
            for gname, gitems in groups.items()
        }

    per_take_summary = []
    for x in raw_takes:
        sc = score_take_e2e(x["rec"], x["events"], x["has_knife"], near_tol=30)
        sc_brief = {k: v for k, v in sc.items() if k != "event_details"}
        per_take_summary.append({
            "clip_id": x["clip_id"],
            "group": x["group"],
            "has_knife": x["has_knife"],
            "total_frames": x["rec"]["total_frames"],
            "duration_s": x["rec"]["duration_s"],
            **sc_brief,
            "missed_events": [e for e in sc["event_details"] if e["status"] == "missed"],
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "config": {
            "backend": backend,
            "device": device,
            "stage1_conf": stage1_conf,
            "stage1_scan_fps": 3.0,
            "static_min_move": 0.15,
            "static_max_move": max_move,
            "arm_hits": arm_hits,
            "hand_max_dist": 0.5,
            "stage2_models": "relabel_v1",
            "stage1_weights": os.path.basename(stage1_weights) if stage1_weights else "default",
            "stage2a_weights": os.path.basename(stage2a_weights) if stage2a_weights else "default",
            "pose_stride": pose_stride,
            "window_len": W,
            "stride": STRIDE,
        },
        "summaries": summaries_by_tol,
        "per_take": per_take_summary,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved full E2E benchmark to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", default="tensorrt", choices=["tensorrt", "pytorch"])
    parser.add_argument("--out", default=os.path.join(REPO_DIR, "results", "e2e_benchmark", "e2e_relabel_v1_trt.json"))
    parser.add_argument("--arm-hits", type=int, default=3)
    parser.add_argument("--max-move", type=float, default=6.0)
    parser.add_argument("--stage1-weights", default=None)
    parser.add_argument("--stage2a-weights", default=None)
    parser.add_argument("--pose-stride", type=int, default=1)
    parser.add_argument("--stage1-conf", type=float, default=STAGE1_DEFAULT_CONF)
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
    else:
        run_benchmark(
            args.device, args.backend, args.out,
            arm_hits=args.arm_hits, max_move=args.max_move,
            stage1_weights=args.stage1_weights, stage2a_weights=args.stage2a_weights,
            pose_stride=args.pose_stride, stage1_conf=args.stage1_conf,
        )
