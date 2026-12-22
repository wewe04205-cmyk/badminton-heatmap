"""Pure-OpenCV auto-labeling script for fixed-camera badminton footage.

Generates 2-class YOLO bounding boxes (`0: player`, `1: feet`) using:
  1. Temporal median background subtraction in CIE Lab color space.
  2. Low-chroma shadow suppression (keeps real foreground, rejects dark floor shadows).
  3. Calibrated court-polygon filtering (rejects spectators, umpires, line judges,
     and frames with >= 3 large blobs such as moppers or set breaks).
  4. Connected-component player selection (strictly 1 far + 1 near player) and
     lower-strip foot box extraction (10% - 19% of player box height).

Strictly ZERO pose-estimation libraries (no MediaPipe/OpenPose/MoveNet/YOLO-Pose)
and ZERO pretrained detection models (no YOLO weights, pure OpenCV + NumPy).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from court_calibration import (
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    NET_Y_M,
    compute_median_background,
    load_calibration,
    project_points,
    write_image_safe,
)

CLASS_PLAYER = 0
CLASS_FEET = 1


def build_court_polygon_mask(
    shape_hw: tuple[int, int],
    H_inv: np.ndarray,
    pad_x_m: float = 0.75,
    pad_y_m: float = 0.85,
) -> np.ndarray:
    """Create a binary mask covering the playable singles/doubles court plus small margin."""
    h, w = shape_hw
    world_quad = np.array(
        [
            [-pad_x_m, -pad_y_m],
            [COURT_WIDTH_M + pad_x_m, -pad_y_m],
            [COURT_WIDTH_M + pad_x_m, COURT_LENGTH_M + pad_y_m],
            [-pad_x_m, COURT_LENGTH_M + pad_y_m],
        ],
        dtype=np.float32,
    )
    img_quad = project_points(world_quad, H_inv)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(img_quad).astype(np.int32), 255)
    return mask


def foreground_mask_lab(
    frame_bgr: np.ndarray,
    bg_lab_f32: np.ndarray,
    court_mask: np.ndarray,
    chroma_thresh: float = 12.0,
    luma_thresh: float = 28.0,
    delta_e_thresh: float = 24.0,
) -> np.ndarray:
    """Compute foreground binary mask via Lab color difference + shadow suppression.

    Cast shadows darken the L channel while leaving chromaticity (a, b) close to
    the background court mat. Combining chromatic delta with a stricter luminance
    gate suppresses soft shadows without eroding player jerseys or shoes.
    """
    fr_lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = fr_lab - bg_lab_f32
    dL = np.abs(diff[:, :, 0])
    dL_signed = diff[:, :, 0]  # negative = darker than background
    dC = np.sqrt(diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
    dE = np.sqrt(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)

    # Strong foreground if chromatic change is clear OR overall Lab distance is large
    fg = (dC >= chroma_thresh) | (dE >= delta_e_thresh) | (dL >= luma_thresh * 1.45)

    # Suppress likely cast shadows: noticeably darker but almost identical chromaticity
    is_shadow = (dL_signed < -8.0) & (dL_signed > -65.0) & (dC < chroma_thresh * 0.9)
    fg = fg & (~is_shadow)

    mask = np.where(fg & (court_mask > 0), 255, 0).astype(np.uint8)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
    return mask


def detect_players_from_mask(
    mask: np.ndarray,
    H: np.ndarray,
    net_y_px: float,
    min_area: int = 700,
    max_area: int = 28000,
    min_h: int = 42,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]] | None:
    """Extract strictly 1 far + 1 near player blob, or return None to reject frame."""
    h, w = mask.shape[:2]
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    far_cands: list[tuple[int, int, int, int, int]] = []
    near_cands: list[tuple[int, int, int, int, int]] = []

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = (int(stats[lbl, i]) for i in range(5))
        if area < min_area or area > max_area or bh < min_h:
            continue
        aspect = bh / max(1.0, float(bw))
        if aspect < 0.75 or aspect > 4.8:
            continue
        # Project bottom-center onto world court plane to verify inside court bounds
        u, v = x + 0.5 * bw, y + bh
        xm, ym = project_points(np.array([[u, v]], dtype=np.float32), H)[0]
        if not (-0.45 <= xm <= COURT_WIDTH_M + 0.45 and -0.55 <= ym <= COURT_LENGTH_M + 0.55):
            continue
        box = (x, y, x + bw, y + bh, area)
        if ym < NET_Y_M and (y + bh) <= net_y_px + 38:
            far_cands.append(box)
        elif ym >= NET_Y_M:
            near_cands.append(box)

    # Reject frames with extra people on court (moppers, coaches, line-call interruptions)
    if len(far_cands) + len(near_cands) != 2:
        return None
    if len(far_cands) != 1 or len(near_cands) != 1:
        return None

    players: list[tuple[int, int, int, int]] = []
    feet_boxes: list[tuple[int, int, int, int]] = []

    for x1, y1, x2, y2, _ in (far_cands[0], near_cands[0]):
        bw = x2 - x1
        bh = y2 - y1
        # Keep slight padding around silhouette for tighter YOLO generalization
        px1 = max(0, x1 - 3)
        py1 = max(0, y1 - 3)
        px2 = min(w - 1, x2 + 3)
        py2 = min(h - 1, y2 + 2)
        players.append((px1, py1, px2, py2))

        # Lower-strip feet box: 10% - 19% of player height, focused on shoe span
        foot_h = int(np.clip(round(bh * 0.145), max(10, int(round(bh * 0.10))), max(12, int(round(bh * 0.19)))))
        fy2 = py2
        fy1 = max(py1, fy2 - foot_h)
        pad_x = int(round(bw * 0.08))
        fx1 = max(0, px1 + pad_x)
        fx2 = min(w - 1, px2 - pad_x)
        if fx2 <= fx1 + 4:
            fx1, fx2 = px1, px2
        feet_boxes.append((fx1, fy1, fx2, fy2))

    return players, feet_boxes


def box_to_yolo_line(cls_id: int, box: tuple[int, int, int, int], img_w: int, img_h: int) -> str:
    x1, y1, x2, y2 = box
    cx = (0.5 * (x1 + x2)) / img_w
    cy = (0.5 * (y1 + y2)) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def save_contact_sheet(samples: list[np.ndarray], out_path: Path, cols: int = 3) -> None:
    if not samples:
        return
    rows = (len(samples) + cols - 1) // cols
    tw, th = 426, 240
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, img in enumerate(samples):
        r, c = divmod(idx, cols)
        tile = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    write_image_safe(out_path, canvas, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-label badminton players & feet using pure-OpenCV Lab background subtraction."
    )
    parser.add_argument("--video", required=True, help="Input fixed-camera match clip (.mp4).")
    parser.add_argument("--calibration", required=True, help="Court calibration JSON from court_calibration.py.")
    parser.add_argument("--out-dir", required=True, help="Output folder (creates images/ and labels/).")
    parser.add_argument("--prefix", default="clip", help="Filename prefix for exported samples.")
    parser.add_argument("--sample-step-sec", type=float, default=1.2, help="Sampling interval in seconds.")
    parser.add_argument("--max-samples", type=int, default=90, help="Maximum accepted frames to export.")
    parser.add_argument("--bg-samples", type=int, default=25, help="Frames sampled to build median background.")
    parser.add_argument("--bg-max-sec", type=float, default=180.0, help="Window used for median background.")
    parser.add_argument("--chroma-thresh", type=float, default=12.0, help="Lab chroma difference threshold.")
    parser.add_argument("--luma-thresh", type=float, default=28.0, help="Lab luminance difference threshold.")
    parser.add_argument("--delta-e-thresh", type=float, default=24.0, help="Combined Lab delta-E threshold.")
    parser.add_argument("--grid-out", default="", help="Optional contact-sheet preview JPEG path.")
    args = parser.parse_args()

    video_path = Path(args.video)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    _, H, H_inv, _ = load_calibration(args.calibration)
    bg_bgr = compute_median_background(video_path, num_samples=args.bg_samples, max_sec=args.bg_max_sec)
    bg_lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = bg_bgr.shape[:2]
    court_mask = build_court_polygon_mask((h, w), H_inv)
    net_pts = project_points(
        np.array([[0.0, NET_Y_M], [COURT_WIDTH_M, NET_Y_M]], dtype=np.float32),
        H_inv,
    )
    net_y_px = float(np.mean(net_pts[:, 1]))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step_frames = max(1, int(round(args.sample_step_sec * fps)))

    accepted = 0
    checked = 0
    preview_tiles: list[np.ndarray] = []

    frame_idx = 0
    while frame_idx < total_frames and accepted < args.max_samples:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        checked += 1
        mask = foreground_mask_lab(
            frame,
            bg_lab,
            court_mask,
            chroma_thresh=args.chroma_thresh,
            luma_thresh=args.luma_thresh,
            delta_e_thresh=args.delta_e_thresh,
        )
        res = detect_players_from_mask(mask, H, net_y_px)
        frame_idx += step_frames
        if res is None:
            continue

        players, feet_boxes = res
        stem = f"{args.prefix}_{accepted:04d}"
        img_out = img_dir / f"{stem}.jpg"
        lbl_out = lbl_dir / f"{stem}.txt"

        write_image_safe(img_out, frame, quality=92)
        lines = [box_to_yolo_line(CLASS_PLAYER, b, w, h) for b in players]
        lines += [box_to_yolo_line(CLASS_FEET, b, w, h) for b in feet_boxes]
        lbl_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if args.grid_out and len(preview_tiles) < 9:
            vis = frame.copy()
            for x1, y1, x2, y2 in players:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            for x1, y1, x2, y2 in feet_boxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            preview_tiles.append(vis)

        accepted += 1

    cap.release()
    if args.grid_out and preview_tiles:
        save_contact_sheet(preview_tiles, Path(args.grid_out))

    stats = {
        "method": "Temporal median background subtraction + Lab chroma shadow suppression + court-polygon filtering (pure OpenCV, zero pose libraries, zero pretrained weights)",
        "video": video_path.name,
        "frames_checked": checked,
        "accepted_images": accepted,
        "players": accepted * 2,
        "feet": accepted * 2,
    }
    (out_dir / f"{args.prefix}_label_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"DONE: checked={checked}, accepted={accepted} (players={accepted * 2}, feet={accepted * 2}) -> {out_dir}")


if __name__ == "__main__":
    main()
