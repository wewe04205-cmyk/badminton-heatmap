"""Build a custom 2-class badminton dataset (`0: player`, `1: feet`) WITHOUT any pose library.

Methodology (100% pose-library-free):
1. For each fixed-camera training clip, compute a temporal median background image to remove moving players.
2. Sample evenly spaced active frames across the clip.
3. Propose candidate person boxes using a generic COCO detector (`yolov8n.pt`, class 0 = person ONLY).
   Keep ONLY boxes whose foot-area center lies inside the calibrated BWF court polygon (expanded by margin)
   so umpires, line judges, ball kids, and spectators are automatically excluded.
4. Subtract the static median background inside each player box (combining Lab color difference and
   non-court-mat mask + morphological cleanup) to isolate the true player silhouette.
5. Derive the `feet` box (`class 1`) from the lowest foreground pixels of the player silhouette while
   suppressing faint cast shadows. When the far player's feet are occluded by the net or too sparse,
   keep `player` (`class 0`) only and omit `feet`.
6. Save YOLO-format labels (`class cx cy w h`), split 80/20 stratified across clips, and write
   4x4 annotated contact sheets for mandatory human visual audit.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from court_calibration import (
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    NET_Y_M,
    compute_median_background,
    load_calibration,
    project_points,
    write_image_safe,
)


def is_inside_court(pt_m: tuple[float, float], margin_x: float = 0.75, margin_y: float = 0.85) -> bool:
    """Return True if projected ground point (x_m, y_m) falls inside playable court bounds."""
    x, y = pt_m
    return (-margin_x <= x <= COURT_WIDTH_M + margin_x) and (-margin_y <= y <= COURT_LENGTH_M + margin_y)


def refine_player_and_feet(
    frame: np.ndarray,
    bg: np.ndarray,
    raw_box: tuple[float, float, float, float],
    is_far_player: bool,
    net_y_px: float | None = None,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int] | None, float]:
    """Refine `player` bbox and derive tight `feet` bbox via background-subtraction silhouette.

    Returns:
        (player_xyxy, feet_xyxy_or_None, foot_fg_ratio)
    """
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in raw_box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W - 1, x2), min(H - 1, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 18 or bh < 35:
        return (x1, y1, x2, y2), None, 0.0

    # Pad horizontally slightly to ensure wide lunges / shoes are not clipped
    pad_x = max(4, int(bw * 0.06))
    pad_b = max(3, int(bh * 0.04))
    cx1, cy1 = max(0, x1 - pad_x), y1
    cx2, cy2 = min(W, x2 + pad_x), min(H, y2 + pad_b)

    roi_f = frame[cy1:cy2, cx1:cx2]
    roi_bg = bg[cy1:cy2, cx1:cx2]
    if roi_f.size == 0 or roi_bg.size == 0:
        return (x1, y1, x2, y2), None, 0.0

    # Lab color distance: chroma (a, b) is much less sensitive to soft floor shadows than luminance (L)
    lab_f = cv2.cvtColor(roi_f, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_bg = cv2.cvtColor(roi_bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    dL = np.abs(lab_f[:, :, 0] - lab_bg[:, :, 0])
    da = lab_f[:, :, 1] - lab_bg[:, :, 1]
    db = lab_f[:, :, 2] - lab_bg[:, :, 2]
    chroma_dist = np.hypot(da, db)
    weighted_dist = np.sqrt((0.55 * dL) ** 2 + (1.45 * chroma_dist) ** 2)

    fg_mask = (weighted_dist > 16.0).astype(np.uint8) * 255
    # Suppress darkened neutral shadows cast on the court mat (low chroma diff, darker L than bg)
    likely_shadow = (chroma_dist < 8.5) & (lab_f[:, :, 0] < lab_bg[:, :, 0] - 4.0) & (lab_f[:, :, 0] > lab_bg[:, :, 0] - 42.0)
    fg_mask[likely_shadow] = 0

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k_open, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k_close, iterations=1)

    rh, rw = fg_mask.shape
    # Check lower band (bottom 26% of candidate person box) for actual shoe/foot foreground pixels
    band_top = int(rh * 0.74)
    # Use a tighter horizontal window based on original YOLO box to avoid racket or watermark bleed
    lx0 = max(0, x1 - cx1 - int(bw * 0.04))
    lx1 = min(rw, x2 - cx1 + int(bw * 0.04))
    lower_fg = fg_mask[band_top:rh, lx0:lx1]

    # Far player's feet are visible through/below the semi-transparent net mesh on broadcast cameras.
    # Only skip feet if the box is abnormally truncated or empty (handled by foreground ratio check below).

    # Connected component filtering inside lower band to discard tiny noise specks
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(lower_fg, connectivity=8)
    clean_lower = np.zeros_like(lower_fg)
    min_area = max(12, int(bh * bw * 0.004))
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            clean_lower[labels == lbl] = 255

    ys, xs = np.nonzero(clean_lower)
    fg_ratio = float(len(ys)) / max(1.0, float(clean_lower.size))

    # Build clean `feet` box covering both shoes/ankles
    if len(ys) >= min_area and fg_ratio >= 0.04:
        # Robust quantiles trim isolated single-pixel outliers
        fx1 = cx1 + lx0 + int(np.percentile(xs, 1))
        fx2 = cx1 + lx0 + int(np.percentile(xs, 99))
        fy2 = cy1 + band_top + int(np.percentile(ys, 99))
        fy1 = cy1 + band_top + int(np.percentile(ys, 2))

        # Ensure anatomically sensible feet box height (10% - 19% of player height)
        target_min_h = max(8, int(bh * 0.10))
        target_max_h = max(12, int(bh * 0.19))
        fy2 = max(fy2, y2 - max(2, int(bh * 0.02)))
        fy2 = min(H - 1, fy2)
        if fy2 - fy1 < target_min_h:
            fy1 = max(y1, fy2 - target_min_h)
        elif fy2 - fy1 > target_max_h:
            fy1 = fy2 - target_max_h

        # Ensure sensible minimum width (>= 22% of player box width) and clamp max width
        min_fw = max(14, int(bw * 0.26))
        if fx2 - fx1 < min_fw:
            mid = 0.5 * (fx1 + fx2)
            fx1 = int(round(mid - min_fw / 2))
            fx2 = int(round(mid + min_fw / 2))
        fx1 = max(max(0, x1 - 4), fx1)
        fx2 = min(min(W - 1, x2 + 4), fx2)

        # Slightly extend player box bottom to include the detected shoe tips if refined lower
        px1, py1, px2, py2 = x1, y1, x2, max(y2, fy2)
        feet_box = (int(fx1), int(fy1), int(fx2), int(fy2))
    else:
        # Fallback for dataset generation:
        # If far player looks heavily occluded by net or almost no silhouette, omit feet box.
        if is_far_player and fg_ratio < 0.025:
            return (x1, y1, x2, y2), None, fg_ratio
        # Otherwise use clean lower 17% anatomical foot band of tightly fitted player box
        f_h = max(10, int(bh * 0.17))
        pad_in = int(bw * 0.08)
        fx1 = max(0, x1 + pad_in)
        fx2 = min(W - 1, x2 - pad_in)
        fy2 = y2
        fy1 = max(y1, y2 - f_h)
        feet_box = (int(fx1), int(fy1), int(fx2), int(fy2))
        px1, py1, px2, py2 = x1, y1, x2, y2

    return (int(px1), int(py1), int(px2), int(py2)), feet_box, fg_ratio


def xyxy_to_yolo(box: tuple[int, int, int, int], w: int, h: int, cls_id: int) -> str:
    """Format (x1, y1, x2, y2) as a normalized YOLO annotation line."""
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, min(float(w), float(x1))), max(0.0, min(float(w), float(x2)))
    y1, y2 = max(0.0, min(float(h), float(y1))), max(0.0, min(float(h), float(y2)))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}"


def draw_annotations(frame: np.ndarray, players: list[tuple[int, int, int, int]], feet_list: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Draw red `player` boxes, green `feet` boxes, and bottom-center foot marker matching heatmap.jpg."""
    vis = frame.copy()
    for (x1, y1, x2, y2) in players:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
    for (fx1, fy1, fx2, fy2) in feet_list:
        cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
        cx = int(round(0.5 * (fx1 + fx2)))
        cy = fy2
        cv2.circle(vis, (cx, cy), 4, (0, 255, 0), -1, cv2.LINE_AA)
    return vis


def make_contact_sheet(images: list[np.ndarray], titles: list[str], out_path: Path, cols: int = 4) -> None:
    """Tile annotated images into a clean visual audit grid."""
    if not images:
        return
    rows = (len(images) + cols - 1) // cols
    tw, th = 420, 236
    sheet = np.full((rows * th, cols * tw, 3), 24, dtype=np.uint8)
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        if idx < len(titles):
            cv2.putText(resized, titles[idx], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(resized, titles[idx], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = resized
    write_image_safe(out_path, sheet, quality=92)


def process_clip(
    clip_name: str,
    video_path: Path,
    calib_json: Path,
    detector: YOLO,
    target_frames: int,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    conf_thres: float = 0.30,
) -> tuple[list[dict], list[np.ndarray], list[str]]:
    """Sample frames from one clip, auto-annotate players + feet, return records + audit samples."""
    _, H, H_inv, _ = load_calibration(calib_json)
    bg = compute_median_background(video_path, num_samples=35, max_sec=end_sec)
    net_mid_px = float(project_points(np.array([[COURT_WIDTH_M / 2.0, NET_Y_M]], dtype=np.float32), H_inv)[0, 1])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open clip: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    f_start = max(0, int(start_sec * fps))
    f_end = total_frames if end_sec is None else min(total_frames, int(end_sec * fps))
    # Oversample slightly so skipping low-quality frames still yields ~target_frames
    cand_count = min(f_end - f_start, int(target_frames * 1.25))
    cand_indices = np.linspace(f_start + int(fps), max(f_start + int(fps) + 1, f_end - int(fps)), num=cand_count, dtype=int)

    records: list[dict] = []
    audit_imgs: list[np.ndarray] = []
    audit_titles: list[str] = []

    for idx in cand_indices:
        if len(records) >= target_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        fh, fw = frame.shape[:2]

        # COCO class 0 = person proposal ONLY (NO pose estimation!)
        res = detector.predict(frame, classes=[0], conf=conf_thres, imgsz=640, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue

        far_cands = []
        near_cands = []
        for box in res.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            bx1, by1, bx2, by2 = xyxy
            bw, bh = bx2 - bx1, by2 - by1
            if bh < fh * 0.08 or bh > fh * 0.58 or bw > fh * 0.35:
                continue
            foot_px = np.array([[0.5 * (bx1 + bx2), by2]], dtype=np.float32)
            xm, ym = project_points(foot_px, H)[0]
            if not is_inside_court((float(xm), float(ym))):
                continue
            if ym < NET_Y_M:
                far_cands.append((conf, (float(bx1), float(by1), float(bx2), float(by2))))
            else:
                near_cands.append((conf, (float(bx1), float(by1), float(bx2), float(by2))))

        # Require BOTH players visible on court and skip court-mopping/break frames (3+ people inside court)
        if not far_cands or not near_cands:
            continue
        if len(far_cands) + len(near_cands) > 2:
            continue

        far_cands.sort(key=lambda t: t[0], reverse=True)
        near_cands.sort(key=lambda t: t[0], reverse=True)
        chosen = [(True, far_cands[0][1]), (False, near_cands[0][1])]

        players_xyxy = []
        feet_xyxy = []
        labels = []
        for is_far, raw_box in chosen:
            p_box, f_box, _ = refine_player_and_feet(frame, bg, raw_box, is_far_player=is_far, net_y_px=net_mid_px)
            players_xyxy.append(p_box)
            labels.append(xyxy_to_yolo(p_box, fw, fh, cls_id=0))
            if f_box is not None:
                feet_xyxy.append(f_box)
                labels.append(xyxy_to_yolo(f_box, fw, fh, cls_id=1))

        rec = {
            "clip": clip_name,
            "stem": f"{clip_name}_{len(records) + 1:04d}",
            "frame_idx": int(idx),
            "timestamp_sec": round(float(idx / fps), 2),
            "width": fw,
            "height": fh,
            "frame": frame,
            "players": players_xyxy,
            "feet": feet_xyxy,
            "labels": labels,
        }
        records.append(rec)

    cap.release()
    # Pick 8 evenly spaced frames for the visual audit sheet
    if records:
        pick = np.linspace(0, len(records) - 1, num=min(8, len(records)), dtype=int)
        for p_i in pick:
            r = records[int(p_i)]
            audit_imgs.append(draw_annotations(r["frame"], r["players"], r["feet"]))
            audit_titles.append(f"{r['stem']} (t={r['timestamp_sec']:.0f}s, P={len(r['players'])}, F={len(r['feet'])})")

    print(
        f"[{clip_name}] Accepted {len(records)} frames "
        f"(players={sum(len(r['players']) for r in records)}, feet={sum(len(r['feet']) for r in records)})"
    )
    return records, audit_imgs, audit_titles


def write_yolo_split(records: list[dict], out_root: Path, split: str) -> tuple[int, int, int]:
    """Write images and YOLO label files for a split (train / val / test)."""
    img_dir = out_root / "images" / split
    lbl_dir = out_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    n_p = n_f = 0
    for r in records:
        write_image_safe(img_dir / f"{r['stem']}.jpg", r["frame"], quality=92)
        (lbl_dir / f"{r['stem']}.txt").write_text("\n".join(r["labels"]) + "\n", encoding="utf-8")
        n_p += len(r["players"])
        n_f += len(r["feet"])
    return len(records), n_p, n_f


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-annotate badminton player+feet dataset (no pose libraries).")
    parser.add_argument("--config", required=True, help="JSON describing train_clips and optional test_clip")
    parser.add_argument("--output-dir", required=True, help="Output YOLO dataset root directory")
    parser.add_argument("--audit-dir", required=True, help="Directory to save contact-sheet audit images")
    parser.add_argument("--samples-dir", default=None, help="Optional dir to copy sample annotated images into repo")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--detector-weights", default="yolov8n.pt", help="COCO person proposal weights")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_root = Path(args.output_dir)
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    audit_dir = Path(args.audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    detector = YOLO(args.detector_weights)
    rng = random.Random(args.seed)

    train_recs: list[dict] = []
    val_recs: list[dict] = []
    per_clip_stats = {}

    all_train_audit_imgs: list[np.ndarray] = []
    all_train_audit_titles: list[str] = []

    for clip in cfg["train_clips"]:
        recs, a_imgs, a_titles = process_clip(
            clip_name=clip["name"],
            video_path=Path(clip["video"]),
            calib_json=Path(clip["calibration"]),
            detector=detector,
            target_frames=int(clip.get("count", 90)),
            start_sec=float(clip.get("start_sec", 0.0)),
            end_sec=clip.get("end_sec"),
            conf_thres=float(clip.get("conf", 0.28)),
        )
        rng.shuffle(recs)
        n_val = max(1, int(round(len(recs) * args.val_ratio)))
        val_recs.extend(recs[:n_val])
        train_recs.extend(recs[n_val:])
        per_clip_stats[clip["name"]] = {
            "total": len(recs),
            "train": len(recs) - n_val,
            "val": n_val,
            "players": sum(len(r["players"]) for r in recs),
            "feet": sum(len(r["feet"]) for r in recs),
        }
        all_train_audit_imgs.extend(a_imgs[:4])
        all_train_audit_titles.extend(a_titles[:4])
        make_contact_sheet(a_imgs, a_titles, audit_dir / f"audit_train_{clip['name']}.jpg", cols=4)

    make_contact_sheet(all_train_audit_imgs, all_train_audit_titles, audit_dir / "audit_train_overview.jpg", cols=4)

    tr_n, tr_p, tr_f = write_yolo_split(train_recs, out_root, "train")
    va_n, va_p, va_f = write_yolo_split(val_recs, out_root, "val")

    test_stats = None
    if cfg.get("test_clip"):
        tc = cfg["test_clip"]
        t_recs, ta_imgs, ta_titles = process_clip(
            clip_name=tc["name"],
            video_path=Path(tc["video"]),
            calib_json=Path(tc["calibration"]),
            detector=detector,
            target_frames=int(tc.get("count", 40)),
            start_sec=float(tc.get("start_sec", 0.0)),
            end_sec=tc.get("end_sec"),
            conf_thres=float(tc.get("conf", 0.28)),
        )
        te_n, te_p, te_f = write_yolo_split(t_recs, out_root, "test")
        make_contact_sheet(ta_imgs, ta_titles, audit_dir / "audit_test_overview.jpg", cols=4)
        test_stats = {"images": te_n, "players": te_p, "feet": te_f}

    # Write Ultralytics data.yaml
    yaml_lines = [
        f"path: {out_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
    ]
    if test_stats is not None:
        yaml_lines.append("test: images/test")
    yaml_lines.extend(["", "names:", "  0: player", "  1: feet", ""])
    (out_root / "data.yaml").write_text("\n".join(yaml_lines), encoding="utf-8")

    summary = {
        "method": "Temporal median background subtraction + Lab chroma shadow suppression + court-polygon filtering (zero pose libraries)",
        "classes": {"0": "player", "1": "feet"},
        "train": {"images": tr_n, "players": tr_p, "feet": tr_f},
        "val": {"images": va_n, "players": va_p, "feet": va_f},
        "test": test_stats,
        "per_train_clip": per_clip_stats,
    }
    (out_root / "dataset_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.samples_dir:
        sdir = Path(args.samples_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_root / "dataset_stats.json", sdir / "dataset_stats.json")
        # Copy clean data.yaml template (relative path)
        template_yaml = "path: ./dataset_yolo\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n  0: player\n  1: feet\n"
        (sdir / "data.yaml").write_text(template_yaml, encoding="utf-8")
        # Copy overview contact sheet for report embedding
        if (audit_dir / "audit_train_overview.jpg").exists():
            shutil.copy2(audit_dir / "audit_train_overview.jpg", sdir / "sample_annotated_grid.jpg")

    print("\n=== DATASET SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
