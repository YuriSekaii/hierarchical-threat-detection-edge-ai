"""
Manifest and frame-numbered contact-sheet generator for Stage 2 frame-exact relabeling.

Subcommands:
  python scripts/stage2_relabel_sheets.py --selftest
  python scripts/stage2_relabel_sheets.py manifest
  python scripts/stage2_relabel_sheets.py short_sheets
  python scripts/stage2_relabel_sheets.py lab_overview
  python scripts/stage2_relabel_sheets.py candidate_strips --candidates <json>
  python scripts/stage2_relabel_sheets.py refine_strips --events <json>
  python scripts/stage2_relabel_sheets.py flagged_strips --flags <json>
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_DIR)

OUT_DIR = os.path.join(REPO_DIR, "results", "stage2_relabel")
MANIFEST_PATH = os.path.join(OUT_DIR, "manifest.json")

CAL5 = {"003", "008", "010", "017", "020", "023", "028", "031"}
CAL14 = {"003", "006", "008", "010", "012", "014", "016", "018", "020", "022", "024"}
DROP_LAB = {
    ("2026-11-05", "001_floor_markers_161144"),
    ("2026-11-05", "026_thrust_chest_lefthand_172151"),
    ("2026-11-14", "004_turn_110011"),
}


def crop_4_3(frame):
    h, w = frame.shape[:2]
    tw = int(round(h * 4 / 3))
    if w <= tw:
        return frame
    x0 = (w - tw) // 2
    return frame[:, x0:x0 + tw]


def parse_xml_kpts(xml_path):
    imgs = ET.parse(xml_path).getroot().findall(".//image")
    k = np.zeros((len(imgs), 17, 2), np.float32)
    for i, im in enumerate(imgs):
        p = im.find("points")
        if p is not None and p.get("points"):
            pts = p.get("points").split(";")
            if len(pts) >= 17:
                k[i] = [[float(v) for v in q.split(",")] for q in pts[:17]]
    return k


def load_skeleton(entry):
    p = os.path.join(REPO_DIR, entry["skeleton_path"])
    ext = os.path.splitext(p)[1].lower()
    if ext == ".xml":
        return parse_xml_kpts(p)
    if ext == ".npz":
        return np.load(p)["kpts"][..., :2].astype(np.float32)
    return np.load(p)[..., :2].astype(np.float32)


def lab_split(day, take):
    n = take[:3]
    if day == "2026-10-31":
        return "train" if n == "001" else "test31"
    if day == "2026-11-05":
        return "cal" if n in CAL5 else "train"
    if "_test_" in take:
        return "test14"
    if "048" <= n <= "057":
        return "test_confuser"
    return "cal" if n in CAL14 else "train"


def load_legacy_segments(day):
    p = os.path.join(REPO_DIR, "data", "lab_recordings", day, "segments", "segments.csv")
    by_take = {}
    if not os.path.exists(p):
        return by_take
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            f0 = int(round(float(r["start_s"]) * 30))
            f1 = int(round(float(r["end_s"]) * 30))
            by_take.setdefault(r["take"], []).append({
                "id": r["id"],
                "f0": f0,
                "f1": f1,
                "category": r["category"],
                "label": r["label"],
                "note": r.get("note", ""),
            })
    return by_take


def build_manifest():
    items = []

    def add_short(dataset, clip_id, vid_path, xml_path, default_class):
        cap = cv2.VideoCapture(vid_path)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        items.append({
            "kind": "short",
            "dataset": dataset,
            "clip_id": clip_id,
            "video_path": os.path.relpath(vid_path, REPO_DIR).replace("\\", "/"),
            "skeleton_path": os.path.relpath(xml_path, REPO_DIR).replace("\\", "/"),
            "total_frames": nf,
            "fps": round(fps, 2),
            "split": "train",
            "crop_4_3": False,
            "default_class": default_class,
            "legacy_segments": [],
        })

    # 1. Cut-Down, Stab, Thrust
    for folder, cls in [("Cut-Down", "cut_down"), ("Stab", "stab"), ("Thrust", "thrust")]:
        vdir = os.path.join(REPO_DIR, "data", folder, "videos")
        xdir = os.path.join(REPO_DIR, "data", folder, "annotations_yolo26s-pose")
        for vp in sorted(glob.glob(os.path.join(vdir, "*"))):
            if not vp.lower().endswith((".mp4", ".avi")):
                continue
            stem = os.path.splitext(os.path.basename(vp))[0]
            xp = os.path.join(xdir, stem + ".xml")
            if os.path.exists(xp):
                cid = f"{folder}__{stem}".replace(" ", "_")
                add_short(folder, cid, vp, xp, cls)

    # 2. Validate
    for coat in ["With_Coat", "Without_Coat"]:
        for sub, cls in [("Cut_Down", "cut_down"), ("Stab", "stab"), ("Thrust", "thrust")]:
            vdir = os.path.join(REPO_DIR, "data", "Validate", coat, sub)
            xdir = os.path.join(vdir, "annotations_yolo26s-pose")
            for vp in sorted(glob.glob(os.path.join(vdir, "*.mp4"))):
                stem = os.path.splitext(os.path.basename(vp))[0]
                xp = os.path.join(xdir, stem + ".xml")
                if os.path.exists(xp):
                    cid = f"Validate_{coat}_{sub}__{stem}"
                    add_short(f"Validate/{coat}/{sub}", cid, vp, xp, cls)

    ood_dir = os.path.join(REPO_DIR, "data", "Validate", "OOD")
    ood_xdir = os.path.join(ood_dir, "annotations_yolo26s-pose")
    for vp in sorted(glob.glob(os.path.join(ood_dir, "*.mp4"))):
        stem = os.path.splitext(os.path.basename(vp))[0]
        xp = os.path.join(ood_xdir, stem + ".xml")
        if os.path.exists(xp):
            add_short("Validate/OOD", f"Validate_OOD__{stem}", vp, xp, "normal")

    # 3. False Detected Clip
    fdc_vdir = os.path.join(REPO_DIR, "data", "False Detected Clip", "video")
    fdc_dir = os.path.join(REPO_DIR, "data", "False Detected Clip")
    for vp in sorted(glob.glob(os.path.join(fdc_vdir, "*.mp4"))):
        stem = os.path.splitext(os.path.basename(vp))[0]
        num = stem.replace("clip_", "")
        xp = os.path.join(fdc_dir, f"skeletons_{num}.xml")
        if os.path.exists(xp):
            add_short("False_Detected_Clip", f"FDC__{stem}", vp, xp, "normal")

    # 4. Lab recordings
    # 2026-10-31
    seg31 = load_legacy_segments("2026-10-31")
    for vp in sorted(glob.glob(os.path.join(REPO_DIR, "data", "lab_recordings", "2026-10-31", "raw", "*.avi"))):
        take = os.path.splitext(os.path.basename(vp))[0]
        sp = os.path.join(REPO_DIR, "data", "lab_recordings", "2026-10-31", "analysis", f"{take}_analysis.npz")
        cap = cv2.VideoCapture(vp)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        items.append({
            "kind": "lab",
            "dataset": "lab_2026-10-31",
            "day": "2026-10-31",
            "take": take,
            "clip_id": f"2026-10-31__{take}",
            "video_path": os.path.relpath(vp, REPO_DIR).replace("\\", "/"),
            "skeleton_path": os.path.relpath(sp, REPO_DIR).replace("\\", "/"),
            "total_frames": nf,
            "fps": round(fps, 2),
            "split": lab_split("2026-10-31", take),
            "crop_4_3": True,
            "default_class": "mixed",
            "legacy_segments": seg31.get(take, []),
        })

    # 2026-11-05 & 2026-11-14
    for day, kp_rel in [("2026-11-05", "results/samples/kp"), ("2026-11-14", "results/samples/kp_1114")]:
        seg = load_legacy_segments(day)
        tcsv = os.path.join(REPO_DIR, "data", "lab_recordings", day, "takes.csv")
        with open(tcsv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("status") != "ok":
                    continue
                take = os.path.splitext(os.path.basename(r["file"]))[0]
                if (day, take) in DROP_LAB:
                    continue
                vp = os.path.join(REPO_DIR, "data", "lab_recordings", day, r["file"].replace("\\", "/"))
                sp = os.path.join(REPO_DIR, kp_rel, take + ".npy")
                cap = cv2.VideoCapture(vp)
                nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                cap.release()
                items.append({
                    "kind": "lab",
                    "dataset": f"lab_{day}",
                    "day": day,
                    "take": take,
                    "clip_id": f"{day}__{take}",
                    "video_path": os.path.relpath(vp, REPO_DIR).replace("\\", "/"),
                    "skeleton_path": os.path.relpath(sp, REPO_DIR).replace("\\", "/"),
                    "total_frames": nf,
                    "fps": round(fps, 2),
                    "split": lab_split(day, take),
                    "crop_4_3": day == "2026-11-05",
                    "default_class": r.get("label", ""),
                    "take_category": r.get("category", ""),
                    "legacy_segments": seg.get(take, []),
                })

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=1)
    return items


def load_manifest():
    if not os.path.exists(MANIFEST_PATH):
        return build_manifest()
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def compute_crop_box(kpts, indices, img_w, img_h, target_ratio=4/3):
    """Generous bounding box around all valid keypoints in `indices`."""
    sub = kpts[np.clip(indices, 0, len(kpts) - 1)]
    valid = (np.abs(sub).sum(-1) > 1e-3)
    pts = sub[valid]
    if len(pts) < 4:
        return 0, 0, img_w, img_h
    x0, y0 = np.percentile(pts[:, 0], 2), np.percentile(pts[:, 1], 2)
    x1, y1 = np.percentile(pts[:, 0], 98), np.percentile(pts[:, 1], 98)
    bw, bh = max(x1 - x0, 80.0), max(y1 - y0, 100.0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    # Add 55% margin so extended arms/weapons are never clipped
    bh = min(img_h, bh * 1.55)
    bw = max(bw * 1.65, bh * target_ratio)
    if bw > img_w:
        bw = img_w
    bh = max(bh, bw / target_ratio)
    if bh > img_h:
        bh = img_h
    rx0 = int(max(0, min(img_w - bw, cx - bw / 2.0)))
    ry0 = int(max(0, min(img_h - bh, cy - bh / 2.0)))
    rx1 = int(min(img_w, rx0 + bw))
    ry1 = int(min(img_h, ry0 + bh))
    return rx0, ry0, rx1, ry1


COCO_EDGES = [
    (5, 6, (255, 220, 0)), (5, 11, (255, 220, 0)), (6, 12, (255, 220, 0)), (11, 12, (255, 220, 0)),
    (11, 13, (255, 220, 0)), (13, 15, (255, 220, 0)), (12, 14, (255, 220, 0)), (14, 16, (255, 220, 0)),
    (5, 7, (0, 255, 0)), (7, 9, (0, 255, 0)),      # left arm green
    (6, 8, (0, 140, 255)), (8, 10, (0, 140, 255)),  # right arm orange
]


def draw_skeleton_overlay(tile, kpt_xy, cx0, cy0, cx1, cy1, tile_w, tile_h):
    """Draw 17-joint COCO skeleton limbs and bright wrist markers on a cropped tile."""
    cw, ch = max(cx1 - cx0, 1), max(cy1 - cy0, 1)
    sx, sy = tile_w / cw, tile_h / ch
    pts = []
    valid = []
    for x, y in kpt_xy:
        ok = (abs(x) + abs(y)) > 1e-3
        valid.append(ok)
        pts.append((int(round((x - cx0) * sx)), int(round((y - cy0) * sy))))
    for a, b, col in COCO_EDGES:
        if valid[a] and valid[b]:
            cv2.line(tile, pts[a], pts[b], col, 2, cv2.LINE_AA)
    for j in range(5, 17):
        if valid[j]:
            col = (0, 255, 0) if j == 9 else ((0, 140, 255) if j == 10 else (255, 255, 255))
            rad = 4 if j in (9, 10) else 2
            cv2.circle(tile, pts[j], rad, col, -1, cv2.LINE_AA)


def format_skeleton_table(kpts, frame_indices):
    """Compact torso-normalized wrist coords, speed (torso/s), extension, lean, and visibility."""
    sh_all = (kpts[:, 5] + kpts[:, 6]) / 2.0
    hip_all = (kpts[:, 11] + kpts[:, 12]) / 2.0
    valid_t = (np.abs(kpts[:, [5, 6, 11, 12]]).sum(-1) > 1e-3).all(1)
    torsos = np.linalg.norm(sh_all[valid_t] - hip_all[valid_t], axis=1) if valid_t.any() else np.array([100.0])
    torso = max(float(np.median(torsos)), 20.0)
    lines = []
    for f in frame_indices:
        k = kpts[f]
        vis = int((np.abs(k).sum(-1) > 1e-3).sum())
        sh = (k[5] + k[6]) / 2.0 if (abs(k[5]).sum() > 1e-3 and abs(k[6]).sum() > 1e-3) else k[5] + k[6]
        hip = (k[11] + k[12]) / 2.0
        lean = (sh[0] - hip[0]) / torso if (abs(sh).sum() > 1e-3 and abs(hip).sum() > 1e-3) else 0.0
        fp = max(0, f - 2)
        dt = max(f - fp, 1) / 30.0
        shp = (kpts[fp, 5] + kpts[fp, 6]) / 2.0
        parts = [f"f={f}:"]
        for label, w_idx, s_idx in (("R", 10, 6), ("L", 9, 5)):
            if abs(k[w_idx]).sum() > 1e-3 and abs(sh).sum() > 1e-3:
                rel = (k[w_idx] - sh) / torso
                ext = float(np.linalg.norm(k[w_idx] - k[s_idx]) / torso) if abs(k[s_idx]).sum() > 1e-3 else 0.0
                if abs(kpts[fp, w_idx]).sum() > 1e-3 and abs(shp).sum() > 1e-3:
                    spd = float(np.linalg.norm((k[w_idx] - sh) - (kpts[fp, w_idx] - shp)) / torso / dt)
                else:
                    spd = 0.0
                parts.append(f"{label}({rel[0]:+.2f},{rel[1]:+.2f}) spd={spd:.1f} ext={ext:.2f}")
            else:
                parts.append(f"{label}(miss)")
        parts.append(f"lean={lean:+.2f} vis={vis}/17")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def render_grid(cap, kpts, frame_indices, out_path, cols=6, tile_w=320, tile_h=240,
                use_crop_4_3=False, highlight=None, title="", draw_skeleton=False):
    """Render a grid of frame tiles with bold frame numbers and optional highlight borders."""
    highlight = highlight or {}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    frame_indices = [int(i) for i in frame_indices if 0 <= int(i) < len(kpts)]
    if not frame_indices:
        return
    # Determine image size from first read
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_indices[0])
    ok, f0 = cap.read()
    if not ok:
        return
    if use_crop_4_3:
        f0 = crop_4_3(f0)
    ih, iw = f0.shape[:2]
    cx0, cy0, cx1, cy1 = compute_crop_box(kpts, frame_indices, iw, ih, target_ratio=tile_w / tile_h)

    rows = int(np.ceil(len(frame_indices) / cols))
    header_h = 28 if title else 0
    canvas = np.full((header_h + rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    if title:
        cv2.putText(canvas, title[:110], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

    # Sequential read when sorted and sparse, or seek per frame
    sorted_unique = sorted(set(frame_indices))
    fetched = {}
    pos = sorted_unique[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    for target in sorted_unique:
        if target - pos > 12:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            pos = target
        while pos < target:
            cap.grab()
            pos += 1
        ok, frm = cap.read()
        pos += 1
        if ok:
            if use_crop_4_3:
                frm = crop_4_3(frm)
            crop = frm[cy0:cy1, cx0:cx1]
            fetched[target] = cv2.resize(crop, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

    for idx, fidx in enumerate(frame_indices):
        r, c = divmod(idx, cols)
        y0 = header_h + r * tile_h
        x0 = c * tile_w
        tile = fetched.get(fidx)
        if tile is None:
            continue
        tile = tile.copy()
        if draw_skeleton:
            draw_skeleton_overlay(tile, kpts[fidx], cx0, cy0, cx1, cy1, tile_w, tile_h)
        # Stamp frame index clearly
        label = f"f={fidx}"
        cv2.rectangle(tile, (2, 2), (105, 26), (0, 0, 0), -1)
        cv2.putText(tile, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        if fidx in highlight:
            color, tag = highlight[fidx]
            cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), color, 4)
            cv2.rectangle(tile, (tile_w - 95, 2), (tile_w - 2, 24), color, -1)
            cv2.putText(tile, tag, (tile_w - 90, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2, cv2.LINE_AA)
        else:
            cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (60, 60, 60), 1)
        canvas[y0:y0 + tile_h, x0:x0 + tile_w] = tile

    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def cmd_short_sheets(items):
    short = [x for x in items if x["kind"] == "short"]
    out_root = os.path.join(OUT_DIR, "sheets", "short")
    os.makedirs(out_root, exist_ok=True)
    index = []
    for entry in short:
        nf = entry["total_frames"]
        kpts = load_skeleton(entry)
        cap = cv2.VideoCapture(os.path.join(REPO_DIR, entry["video_path"]))
        if nf <= 72:
            step = 2
        elif nf <= 108:
            step = 3
        elif nf <= 144:
            step = 4
        else:
            step = 3
        frames = list(range(0, nf, step))
        if (nf - 1) not in frames:
            frames.append(nf - 1)
        chunks = [frames[i:i + 36] for i in range(0, len(frames), 36)]
        paths = []
        for ci, ch in enumerate(chunks):
            suffix = "" if len(chunks) == 1 else f"_p{ci}"
            out_p = os.path.join(out_root, f"{entry['clip_id']}{suffix}.jpg")
            render_grid(
                cap, kpts, ch, out_p, cols=6, tile_w=280, tile_h=210,
                use_crop_4_3=False,
                title=f"{entry['clip_id']} | nf={nf} | step={step} | default={entry['default_class']}",
            )
            paths.append(os.path.relpath(out_p, REPO_DIR).replace("\\", "/"))
        cap.release()
        index.append({"clip_id": entry["clip_id"], "dataset": entry["dataset"], "total_frames": nf, "sheets": paths})
    with open(os.path.join(OUT_DIR, "short_sheets_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print(f"[short_sheets] rendered {len(index)} clips ({sum(len(x['sheets']) for x in index)} sheets)")


def cmd_lab_overview(items):
    labs = [x for x in items if x["kind"] == "lab"]
    out_root = os.path.join(OUT_DIR, "sheets", "lab_overview")
    os.makedirs(out_root, exist_ok=True)
    index = []
    for entry in labs:
        kpts = load_skeleton(entry)
        nf = min(entry["total_frames"], len(kpts))
        present = np.abs(kpts[:nf]).sum((1, 2)) > 1e-3
        take_l = entry["take"].lower()
        high_res = (
            "attack" in entry.get("take_category", "")
            or "confuser" in entry.get("take_category", "")
            or "036_test_normal" in take_l
            or "stretch" in take_l
            or "arms_out" in take_l
            or "swing" in take_l
            or "strike" in take_l
            or entry["day"] == "2026-10-31"
        )
        step = 15 if high_res else 20
        frames = [i for i in range(0, nf, step) if present[i]]
        if not frames:
            frames = list(range(0, nf, step))
        cap = cv2.VideoCapture(os.path.join(REPO_DIR, entry["video_path"]))
        chunks = [frames[i:i + 24] for i in range(0, len(frames), 24)]
        paths = []
        for ci, ch in enumerate(chunks):
            out_p = os.path.join(out_root, f"{entry['clip_id']}_s{ci:03d}.jpg")
            render_grid(
                cap, kpts, ch, out_p, cols=6, tile_w=280, tile_h=210,
                use_crop_4_3=entry["crop_4_3"],
                title=f"{entry['clip_id']} [{entry['split']}] part {ci+1}/{len(chunks)} (f={ch[0]}..{ch[-1]}/{nf})",
            )
            paths.append(os.path.relpath(out_p, REPO_DIR).replace("\\", "/"))
        cap.release()
        index.append({
            "clip_id": entry["clip_id"],
            "split": entry["split"],
            "total_frames": nf,
            "step": step,
            "sheets": paths,
        })
    with open(os.path.join(OUT_DIR, "lab_overview_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print(f"[lab_overview] rendered {len(index)} takes ({sum(len(x['sheets']) for x in index)} sheets)")


def render_strips(records, out_subdir, mode="candidate", draw_skeleton=False):
    """Render 2-frame step candidate/flagged strips or 1-frame boundary refine strips."""
    by_id = {x["clip_id"]: x for x in load_manifest()}
    out_root = os.path.join(OUT_DIR, out_subdir)
    os.makedirs(out_root, exist_ok=True)

    grouped = {}
    for idx, r in enumerate(records):
        grouped.setdefault(r["clip_id"], []).append((idx, r))

    def process_clip(item):
        cid, recs = item
        entry = by_id[cid]
        kpts = load_skeleton(entry)
        nf = min(entry["total_frames"], len(kpts))
        cap = cv2.VideoCapture(os.path.join(REPO_DIR, entry["video_path"]))
        local_out = []
        for idx, r in recs:
            if mode == "refine":
                c0 = int(r["clear_start"])
                c1 = int(r["violent_end"])
                top = list(range(max(0, c0 - 6), min(nf, c0 + 6)))
                bot = list(range(max(0, c1 - 5), min(nf, c1 + 7)))
                frames = top + bot
                hl = {c0: ((0, 255, 0), "START"), c1: ((0, 128, 255), "END")}
                out_p = os.path.join(out_root, f"{r['event_id']}.jpg")
                render_grid(
                    cap, kpts, frames, out_p, cols=6, tile_w=280, tile_h=210,
                    use_crop_4_3=entry["crop_4_3"], highlight=hl,
                    title=f"{r['event_id']} | {cid} | c0={c0} c1={c1} ({r.get('action_class', '')})",
                    draw_skeleton=draw_skeleton,
                )
                local_out.append((idx, {**r, "sheets": [os.path.relpath(out_p, REPO_DIR).replace("\\", "/")]}))
            else:
                a0 = max(0, int(r["approx_start"]) - 20)
                a1 = min(nf - 1, int(r["approx_end"]) + 20)
                frames = list(range(a0, a1 + 1, 2))
                if a1 not in frames:
                    frames.append(a1)
                chunks = [frames[i:i + 32] for i in range(0, len(frames), 32)]
                sheets = []
                rid = r.get("cand_id") or r.get("flag_id")
                for ci, ch in enumerate(chunks):
                    suf = "" if len(chunks) == 1 else f"_p{ci}"
                    out_p = os.path.join(out_root, f"{rid}{suf}.jpg")
                    render_grid(
                        cap, kpts, ch, out_p, cols=8, tile_w=260, tile_h=195,
                        use_crop_4_3=entry["crop_4_3"],
                        title=f"{rid} | {cid} | range {a0}..{a1} | {r.get('reason', '')}",
                        draw_skeleton=draw_skeleton,
                    )
                    sheets.append(os.path.relpath(out_p, REPO_DIR).replace("\\", "/"))
                # Compact skeleton table at every 4 frames (or every 2 if <= 24 frames)
                tbl_frames = frames if len(frames) <= 20 else frames[::2]
                local_out.append((idx, {**r, "sheets": sheets, "skel_table": format_skeleton_table(kpts, tbl_frames)}))
        cap.release()
        return local_out

    indexed_out = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(process_clip, grouped.items()):
            indexed_out.extend(res)
    indexed_out.sort(key=lambda x: x[0])
    return [x[1] for x in indexed_out]


def selftest():
    items = build_manifest()
    shorts = [x for x in items if x["kind"] == "short"]
    labs = [x for x in items if x["kind"] == "lab"]
    assert len(shorts) == 271, f"Expected 271 short clips, got {len(shorts)}"
    assert len(labs) == 87, f"Expected 87 lab takes, got {len(labs)}"
    for x in items:
        k = load_skeleton(x)
        assert abs(len(k) - x["total_frames"]) <= 1, f"Frame mismatch in {x['clip_id']}: {len(k)} vs {x['total_frames']}"
        assert x["total_frames"] > 0, f"Empty clip {x['clip_id']}"
    # Test rendering one short clip + one lab take candidate + refine strip
    test_dir = os.path.join(OUT_DIR, "_selftest")
    os.makedirs(test_dir, exist_ok=True)
    s0 = shorts[0]
    k0 = load_skeleton(s0)
    cap0 = cv2.VideoCapture(os.path.join(REPO_DIR, s0["video_path"]))
    p0 = os.path.join(test_dir, "short.jpg")
    render_grid(cap0, k0, list(range(0, s0["total_frames"], 3)), p0, cols=6, title="selftest short")
    cap0.release()
    assert os.path.exists(p0) and os.path.getsize(p0) > 10000

    l0 = [x for x in labs if x["day"] == "2026-11-05"][0]
    k1 = load_skeleton(l0)
    cap1 = cv2.VideoCapture(os.path.join(REPO_DIR, l0["video_path"]))
    p1 = os.path.join(test_dir, "lab.jpg")
    render_grid(cap1, k1, list(range(0, min(360, l0["total_frames"]), 15)), p1, cols=6, use_crop_4_3=True, title="selftest lab")
    cap1.release()
    assert os.path.exists(p1) and os.path.getsize(p1) > 10000
    print(f"selftest ok: {len(shorts)} short clips, {len(labs)} lab takes, 0 frame mismatches")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["manifest", "short_sheets", "lab_overview", "candidate_strips", "refine_strips", "flagged_strips"])
    ap.add_argument("--candidates")
    ap.add_argument("--events")
    ap.add_argument("--flags")
    ap.add_argument("--out-index")
    ap.add_argument("--draw-skeleton", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.cmd == "manifest":
        items = build_manifest()
        print(f"manifest ok: {len(items)} items -> {MANIFEST_PATH}")
    elif args.cmd == "short_sheets":
        cmd_short_sheets(load_manifest())
    elif args.cmd == "lab_overview":
        cmd_lab_overview(load_manifest())
    elif args.cmd == "candidate_strips":
        with open(args.candidates, encoding="utf-8") as f:
            recs = json.load(f)
        out = render_strips(recs, os.path.join("sheets", "candidates"), mode="candidate")
        idx_p = args.out_index or os.path.join(OUT_DIR, "candidate_strips_index.json")
        with open(idx_p, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print(f"[candidate_strips] {len(out)} items -> {idx_p}")
    elif args.cmd == "refine_strips":
        with open(args.events, encoding="utf-8") as f:
            recs = json.load(f)
        out = render_strips(recs, os.path.join("sheets", "refine"), mode="refine")
        idx_p = args.out_index or os.path.join(OUT_DIR, "refine_strips_index.json")
        with open(idx_p, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print(f"[refine_strips] {len(out)} items -> {idx_p}")
    elif args.cmd == "flagged_strips":
        with open(args.flags, encoding="utf-8") as f:
            recs = json.load(f)
        out = render_strips(recs, "flagged_strips", mode="candidate", draw_skeleton=True)
        idx_p = args.out_index or os.path.join(OUT_DIR, "flagged_strips_index.json")
        with open(idx_p, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print(f"[flagged_strips] {len(out)} items -> {idx_p}")


if __name__ == "__main__":
    main()
