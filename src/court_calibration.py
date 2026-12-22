"""Badminton court corner detection, interactive calibration, and Homography utilities.

Official BWF badminton court dimensions (in meters):
- Total doubles width (X):  6.10 m  (0.00 to 6.10)
- Total court length (Y):  13.40 m  (0.00 = far baseline, 13.40 = near baseline)
- Singles sideline inset:   0.46 m  (singles X: 0.46 to 5.64)
- Net position (Y):         6.70 m
- Short service lines (Y):  6.70 - 1.98 = 4.72 m (far), 6.70 + 1.98 = 8.68 m (near)
- Doubles long service (Y): 0.76 m (far), 13.40 - 0.76 = 12.64 m (near)
- Center line (X):          3.05 m (from baseline to short service line on each side)

Corner order convention: [TL, TR, BR, BL]
  TL -> (0.00, 0.00)  far-left outer doubles corner
  TR -> (6.10, 0.00)  far-right outer doubles corner
  BR -> (6.10, 13.40) near-right outer doubles corner
  BL -> (0.00, 13.40) near-left outer doubles corner
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

COURT_WIDTH_M = 6.10
COURT_LENGTH_M = 13.40
SINGLES_INSET_M = 0.46
SHORT_SERVICE_FROM_NET_M = 1.98
DOUBLES_LONG_SERVICE_INSET_M = 0.76
NET_Y_M = COURT_LENGTH_M / 2.0  # 6.70 m
CENTER_X_M = COURT_WIDTH_M / 2.0  # 3.05 m

COURT_CORNERS_M = np.array(
    [
        [0.0, 0.0],  # TL (far-left)
        [COURT_WIDTH_M, 0.0],  # TR (far-right)
        [COURT_WIDTH_M, COURT_LENGTH_M],  # BR (near-right)
        [0.0, COURT_LENGTH_M],  # BL (near-left)
    ],
    dtype=np.float32,
)

# All official BWF court line segments: ((x1, y1), (x2, y2)) in meters
BWF_LINES_M: list[tuple[tuple[float, float], tuple[float, float]]] = [
    # Outer doubles rectangle
    ((0.0, 0.0), (COURT_WIDTH_M, 0.0)),
    ((0.0, COURT_LENGTH_M), (COURT_WIDTH_M, COURT_LENGTH_M)),
    ((0.0, 0.0), (0.0, COURT_LENGTH_M)),
    ((COURT_WIDTH_M, 0.0), (COURT_WIDTH_M, COURT_LENGTH_M)),
    # Singles sidelines
    ((SINGLES_INSET_M, 0.0), (SINGLES_INSET_M, COURT_LENGTH_M)),
    ((COURT_WIDTH_M - SINGLES_INSET_M, 0.0), (COURT_WIDTH_M - SINGLES_INSET_M, COURT_LENGTH_M)),
    # Doubles long service lines
    ((0.0, DOUBLES_LONG_SERVICE_INSET_M), (COURT_WIDTH_M, DOUBLES_LONG_SERVICE_INSET_M)),
    ((0.0, COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M), (COURT_WIDTH_M, COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M)),
    # Short service lines
    ((0.0, NET_Y_M - SHORT_SERVICE_FROM_NET_M), (COURT_WIDTH_M, NET_Y_M - SHORT_SERVICE_FROM_NET_M)),
    ((0.0, NET_Y_M + SHORT_SERVICE_FROM_NET_M), (COURT_WIDTH_M, NET_Y_M + SHORT_SERVICE_FROM_NET_M)),
    # Center lines (from baselines to short service lines)
    ((CENTER_X_M, 0.0), (CENTER_X_M, NET_Y_M - SHORT_SERVICE_FROM_NET_M)),
    ((CENTER_X_M, NET_Y_M + SHORT_SERVICE_FROM_NET_M), (CENTER_X_M, COURT_LENGTH_M)),
    # Net line (ground projection)
    ((0.0, NET_Y_M), (COURT_WIDTH_M, NET_Y_M)),
]

# Standard internal BWF intersections for reprojection error validation (name -> (x_m, y_m))
INTERNAL_CHECKPOINTS_M: dict[str, tuple[float, float]] = {
    "far_short_left_singles": (SINGLES_INSET_M, NET_Y_M - SHORT_SERVICE_FROM_NET_M),
    "far_short_center": (CENTER_X_M, NET_Y_M - SHORT_SERVICE_FROM_NET_M),
    "far_short_right_singles": (COURT_WIDTH_M - SINGLES_INSET_M, NET_Y_M - SHORT_SERVICE_FROM_NET_M),
    "near_short_left_singles": (SINGLES_INSET_M, NET_Y_M + SHORT_SERVICE_FROM_NET_M),
    "near_short_center": (CENTER_X_M, NET_Y_M + SHORT_SERVICE_FROM_NET_M),
    "near_short_right_singles": (COURT_WIDTH_M - SINGLES_INSET_M, NET_Y_M + SHORT_SERVICE_FROM_NET_M),
    "near_long_left_singles": (SINGLES_INSET_M, COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M),
    "near_long_center": (CENTER_X_M, COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M),
    "near_long_right_singles": (COURT_WIDTH_M - SINGLES_INSET_M, COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M),
    "far_long_center": (CENTER_X_M, DOUBLES_LONG_SERVICE_INSET_M),
}


def write_image_safe(path: str | Path, image: np.ndarray, quality: int = 95) -> bool:
    """Save image reliably on Windows paths."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        return False
    p.write_bytes(buf.tobytes())
    return True


def read_image_safe(path: str | Path) -> np.ndarray:
    """Read image reliably on Windows paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def compute_homography(corners_px: Iterable[Iterable[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute forward (image -> court meters) and inverse (court meters -> image) Homography."""
    pts = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    H, _ = cv2.findHomography(pts, COURT_CORNERS_M, method=0)
    if H is None:
        raise ValueError(f"Could not compute Homography from corners: {pts.tolist()}")
    H_inv = np.linalg.inv(H)
    return H, H_inv


def project_points(points_xy: np.ndarray | list[tuple[float, float]], H: np.ndarray) -> np.ndarray:
    """Apply a 3x3 Homography matrix to an (N, 2) array of points."""
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(pts, H)
    return projected.reshape(-1, 2)


def _line_intersection(l1: tuple[float, float, float, float], l2: tuple[float, float, float, float]) -> tuple[float, float] | None:
    """Compute intersection of two line segments given as (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def _fit_line_from_points(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Fit a robust line using Huber loss (cv2.DIST_HUBER) and return two far-apart endpoints."""
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    return (float(x0 - vx * 2000), float(y0 - vy * 2000), float(x0 + vx * 2000), float(y0 + vy * 2000))


def _score_bwf_alignment(corners: np.ndarray, lines_mask_dilated: np.ndarray, h: int, w: int) -> float:
    """Score how tightly a candidate [TL, TR, BR, BL] trapezoid matches white BWF lines."""
    top_w = float(corners[1, 0] - corners[0, 0])
    bot_w = float(corners[2, 0] - corners[3, 0])
    if top_w < w * 0.15 or bot_w < w * 0.32 or bot_w <= top_w:
        return -1.0
    taper = top_w / bot_w
    if taper < 0.35 or taper > 0.90:
        return -1.0
    if corners[:, 0].min() < -0.1 * w or corners[:, 0].max() > 1.1 * w:
        return -1.0
    if corners[:, 1].min() < -0.05 * h or corners[:, 1].max() > 1.05 * h:
        return -1.0
    left_h = float(corners[3, 1] - corners[0, 1])
    right_h = float(corners[2, 1] - corners[1, 1])
    if min(left_h, right_h) < h * 0.28:
        return -1.0

    _, H_inv = compute_homography(corners)
    t_vals = np.linspace(0.0, 1.0, 40, dtype=np.float32)
    hits = 0.0
    total = 0.0
    for p1_m, p2_m in BWF_LINES_M:
        if p1_m[1] == NET_Y_M and p2_m[1] == NET_Y_M:
            continue
        seg_m = np.stack(
            [
                p1_m[0] + t_vals * (p2_m[0] - p1_m[0]),
                p1_m[1] + t_vals * (p2_m[1] - p1_m[1]),
            ],
            axis=1,
        )
        proj = project_points(seg_m, H_inv)
        xs = np.round(proj[:, 0]).astype(np.int32)
        ys = np.round(proj[:, 1]).astype(np.int32)
        inb = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if np.any(inb):
            hits += float((lines_mask_dilated[ys[inb], xs[inb]] > 0).sum())
            total += float(len(xs))
        else:
            total += float(len(xs))
    if total <= 0:
        return -1.0
    return hits / total


def auto_detect_court_corners(frame: np.ndarray) -> np.ndarray:
    """Automatically detect the 4 outer BWF doubles court corners [TL, TR, BR, BL] using OpenCV.

    Algorithm:
    1. Segment green or blue court mat strictly by **central court ROI** dominance
       (prevents large blue arena surrounds on Denmark/China Open from hijacking a green court).
    2. Extract bright white court-line pixels strictly inside the eroded mat mask.
    3. Detect straight line segments with probabilistic Hough transform (HoughLinesP),
       enforcing perspective slope sign (left sidelines lean inward upward, right lean inward upward).
    4. Score up to top-3 left × top-3 right sideline clusters (and top/2nd-top baseline clusters)
       against the official 12-line BWF court model via `_score_bwf_alignment`.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Support green courts (including blue-surround arenas like Denmark/China Open)
    # and genuinely blue courts (e.g., HYLO Open) by sampling the central court ROI.
    green_mask = cv2.inRange(hsv, np.array([35, 35, 35]), np.array([92, 255, 255]))
    blue_mask = cv2.inRange(hsv, np.array([96, 55, 40]), np.array([130, 255, 255]))
    ry0, ry1 = int(h * 0.42), int(h * 0.84)
    rx0, rx1 = int(w * 0.30), int(w * 0.70)
    green_center = int(cv2.countNonZero(green_mask[ry0:ry1, rx0:rx1]))
    blue_center = int(cv2.countNonZero(blue_mask[ry0:ry1, rx0:rx1]))
    if green_center > 500 and green_center >= 0.45 * blue_center:
        mat_mask = green_mask
    else:
        mat_mask = blue_mask

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No court mat region detected in frame.")

    # Prefer the largest contour overlapping the central ROI (ignores stray side green/blue banners)
    def contour_center_score(cnt: np.ndarray) -> float:
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(m, [cnt], -1, 255, -1)
        overlap = int(cv2.countNonZero(m[ry0:ry1, rx0:rx1]))
        return float(overlap) * 4.0 + float(cv2.contourArea(cnt))

    largest = max(contours, key=contour_center_score)
    hull = cv2.convexHull(largest)
    clean_mat = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(clean_mat, hull, 255)

    # Extract crisp white court lines using local adaptive lightness + low saturation
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    s_chan = hsv[:, :, 1]
    gray_blur = cv2.GaussianBlur(l_chan, (5, 5), 0)
    tophat_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    tophat = cv2.morphologyEx(gray_blur, cv2.MORPH_TOPHAT, tophat_k)
    _, white_th = cv2.threshold(tophat, 20, 255, cv2.THRESH_BINARY)
    low_sat = cv2.inRange(s_chan, 0, 125)
    bright = cv2.inRange(l_chan, 130, 255)
    lines_mask = cv2.bitwise_and(white_th, cv2.bitwise_and(low_sat, bright))
    inner_mat_loose = cv2.erode(clean_mat, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    lines_mask = cv2.bitwise_and(lines_mask, inner_mat_loose)
    lines_mask_dilated = cv2.dilate(lines_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)

    raw_lines = cv2.HoughLinesP(
        lines_mask,
        rho=1,
        theta=np.pi / 180.0,
        threshold=45,
        minLineLength=max(35, int(w * 0.05)),
        maxLineGap=30,
    )

    approx_pts = hull.reshape(-1, 2).astype(np.float32)
    s = approx_pts.sum(axis=1)
    diff = np.diff(approx_pts, axis=1).reshape(-1)
    hull_corners = np.array(
        [
            approx_pts[np.argmin(s)],
            approx_pts[np.argmin(diff)],
            approx_pts[np.argmax(s)],
            approx_pts[np.argmax(diff)],
        ],
        dtype=np.float32,
    )

    if raw_lines is None or len(raw_lines) < 4:
        return hull_corners

    horiz_segs: list[tuple[float, float, float, float, float]] = []
    left_segs: list[tuple[float, float, float, float, float]] = []
    right_segs: list[tuple[float, float, float, float, float]] = []

    cx = w / 2.0
    for seg in raw_lines.reshape(-1, 4):
        x1, y1, x2, y2 = map(float, seg)
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < 35:
            continue
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        if angle > 90:
            angle = 180 - angle

        mid_x = 0.5 * (x1 + x2)
        mid_y = 0.5 * (y1 + y2)
        if angle < 6.0 and length >= w * 0.10:
            if h * 0.25 <= mid_y <= h * 0.99:
                horiz_segs.append((x1, y1, x2, y2, mid_y))
        elif 40.0 <= angle <= 88.0 and length >= h * 0.08:
            # Normalize top->bottom and enforce true perspective converging slope sign
            if y1 <= y2:
                xt, yt, xb, yb = x1, y1, x2, y2
            else:
                xt, yt, xb, yb = x2, y2, x1, y1
            slope = (xb - xt) / max(1.0, yb - yt)
            if mid_x < cx and -1.10 <= slope <= -0.04:
                left_segs.append((xt, yt, xb, yb, mid_x))
            elif mid_x >= cx and 0.04 <= slope <= 1.10:
                right_segs.append((xt, yt, xb, yb, mid_x))

    if len(horiz_segs) < 2 or not left_segs or not right_segs:
        return hull_corners

    y_ref = 0.70 * h

    def x_at_y(seg_t: tuple, yv: float) -> float:
        x1, y1, x2, y2 = seg_t[:4]
        if abs(y2 - y1) < 1e-6:
            return 0.5 * (x1 + x2)
        return x1 + (yv - y1) * (x2 - x1) / (y2 - y1)

    def pts_of(cluster: list[tuple[float, float, float, float, float]]) -> np.ndarray:
        arr = []
        for x1, y1, x2, y2, _ in cluster:
            arr.append([x1, y1])
            arr.append([x2, y2])
        return np.array(arr, dtype=np.float32)

    def build_x_clusters(segs: list[tuple[float, float, float, float, float]], reverse: bool, max_k: int = 3):
        items = sorted([(x_at_y(s_, y_ref), s_) for s_ in segs], key=lambda p: p[0], reverse=reverse)
        clusters: list[list[tuple[float, float, float, float, float]]] = []
        anchors: list[float] = []
        for xv, seg_ in items:
            if not anchors or abs(xv - anchors[-1]) > w * 0.015:
                clusters.append([seg_])
                anchors.append(xv)
            else:
                clusters[-1].append(seg_)
        return clusters[:max_k]

    def build_y_clusters(segs: list[tuple[float, float, float, float, float]]):
        items = sorted(segs, key=lambda t: t[4])
        clusters: list[list[tuple[float, float, float, float, float]]] = []
        anchors: list[float] = []
        for seg_ in items:
            if not anchors or abs(seg_[4] - anchors[-1]) > h * 0.018:
                clusters.append([seg_])
                anchors.append(seg_[4])
            else:
                clusters[-1].append(seg_)
        return clusters

    left_clusters = build_x_clusters(left_segs, reverse=False, max_k=3)
    right_clusters = build_x_clusters(right_segs, reverse=True, max_k=3)

    central_band = clean_mat[:, int(cx - w * 0.12) : int(cx + w * 0.12)]
    nz_y = np.where(central_band > 0)[0]
    mat_top_y = float(np.percentile(nz_y, 2)) if len(nz_y) else h * 0.25

    best_score = -1.0
    best_corners: np.ndarray | None = None

    for lc in left_clusters:
        left_line = _fit_line_from_points(pts_of(lc))
        for rc in right_clusters:
            right_line = _fit_line_from_points(pts_of(rc))

            def inside_band(seg_t: tuple[float, float, float, float, float]) -> bool:
                x1, y1, x2, y2, my = seg_t
                xl = x_at_y(left_line, my)
                xr = x_at_y(right_line, my)
                span = xr - xl
                if span < w * 0.18:
                    return False
                seg_x_lo, seg_x_hi = min(x1, x2), max(x1, x2)
                return seg_x_lo >= xl - span * 0.08 and seg_x_hi <= xr + span * 0.08

            hv = [s_ for s_ in horiz_segs if inside_band(s_) and s_[4] >= mat_top_y + 3]
            if len(hv) < 2:
                hv = [s_ for s_ in horiz_segs if inside_band(s_)]
            if len(hv) < 2:
                continue

            y_clusters = build_y_clusters(hv)
            if len(y_clusters) < 2:
                continue

            top_cands = y_clusters[: min(5, len(y_clusters) - 1)]
            bot_cands = y_clusters[max(1, len(y_clusters) - 3) :]
            for tc in top_cands:
                top_line = _fit_line_from_points(pts_of(tc))
                for bc in bot_cands:
                    if bc is tc:
                        continue
                    bot_line = _fit_line_from_points(pts_of(bc))
                    tl = _line_intersection(top_line, left_line)
                    tr = _line_intersection(top_line, right_line)
                    br = _line_intersection(bot_line, right_line)
                    bl = _line_intersection(bot_line, left_line)
                    if any(p is None for p in (tl, tr, br, bl)):
                        continue
                    cand = np.array([tl, tr, br, bl], dtype=np.float32)
                    score = _score_bwf_alignment(cand, lines_mask_dilated, h, w)
                    if score > best_score:
                        best_score = score
                        best_corners = cand

    if best_corners is not None and best_score >= 0.18:
        return best_corners
    return hull_corners


def compute_median_background(video_path: str | Path, num_samples: int = 35, max_sec: float | None = None) -> np.ndarray:
    """Compute a clean static-camera median background image (removes moving players!)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    limit = total if max_sec is None else min(total, int(max_sec * fps))
    idxs = np.linspace(0, max(0, limit - 1), num=min(num_samples, max(1, limit)), dtype=int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not read sample frames from {video_path}")
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def draw_bwf_overlay(
    frame: np.ndarray,
    corners_px: Iterable[Iterable[float]],
    H_inv: np.ndarray | None = None,
    line_color: tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
    draw_labels: bool = True,
) -> np.ndarray:
    """Project official BWF court lines back onto a camera frame for visual verification."""
    vis = frame.copy()
    pts = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    if H_inv is None:
        _, H_inv = compute_homography(pts)

    for p1_m, p2_m in BWF_LINES_M:
        is_net = (p1_m[1] == NET_Y_M and p2_m[1] == NET_Y_M)
        col = (255, 200, 0) if is_net else line_color
        p_px = project_points(np.array([p1_m, p2_m], dtype=np.float32), H_inv)
        a = (int(round(p_px[0, 0])), int(round(p_px[0, 1])))
        b = (int(round(p_px[1, 0])), int(round(p_px[1, 1])))
        cv2.line(vis, a, b, col, thickness, cv2.LINE_AA)

    h, w = vis.shape[:2]
    names = ["TL (0,0)", "TR (6.1,0)", "BR (6.1,13.4)", "BL (0,13.4)"]
    for i, (x, y) in enumerate(pts):
        pt = (int(round(x)), int(round(y)))
        cv2.circle(vis, pt, 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, pt, 9, (255, 255, 255), 2, cv2.LINE_AA)
        if draw_labels:
            label = names[i]
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.52
            (tw, th), base = cv2.getTextSize(label, font, scale, 1)
            pad_x, pad_y = 7, 5
            if i == 0:  # TL -> upper-left outside court
                bx = pt[0] - tw - 18 - pad_x
                by = pt[1] - th // 2 - 14 - pad_y
            elif i == 1:  # TR -> upper-right outside court
                bx = pt[0] + 18 - pad_x
                by = pt[1] - th // 2 - 14 - pad_y
            elif i == 2:  # BR -> right outside court
                bx = pt[0] + 16
                by = pt[1] - (th + 2 * pad_y) // 2 - 2
            else:  # BL -> left outside court
                bx = pt[0] - (tw + 2 * pad_x) - 16
                by = pt[1] - (th + 2 * pad_y) // 2 - 2

            bw = tw + 2 * pad_x
            bh = th + 2 * pad_y
            bx = max(6, min(w - bw - 6, bx))
            by = max(6, min(h - bh - 6, by))

            # Crisp dark semi-opaque pill box + thin yellow/cyan border
            overlay_roi = vis[by : by + bh, bx : bx + bw]
            bg = np.full_like(overlay_roi, (20, 32, 24))
            cv2.addWeighted(bg, 0.88, overlay_roi, 0.12, 0, dst=overlay_roi)
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 235, 255), 1, cv2.LINE_AA)
            cv2.putText(vis, label, (bx + pad_x, by + pad_y + th - 1), font, scale, (245, 252, 248), 1, cv2.LINE_AA)
    return vis


def detect_white_line_centroid_near(
    frame: np.ndarray,
    approx_px: tuple[float, float],
    search_radius: int = 10,
) -> tuple[float, float]:
    """Refine a projected court intersection point to the local peak white-line pixel."""
    h, w = frame.shape[:2]
    cx, cy = int(round(approx_px[0])), int(round(approx_px[1]))
    x0, x1 = max(0, cx - search_radius), min(w, cx + search_radius + 1)
    y0, y1 = max(0, cy - search_radius), min(h, cy + search_radius + 1)
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0:
        return approx_px

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # White court lines: high Value, low Saturation
    score = hsv[:, :, 2].astype(np.float32) - 0.85 * hsv[:, :, 1].astype(np.float32)
    thresh = np.percentile(score, 85)
    mask = score >= max(thresh, 100.0)
    if not np.any(mask):
        return approx_px
    ys, xs = np.nonzero(mask)
    weights = np.clip(score[ys, xs] - score.min(), 1e-3, None)
    rx = float(x0 + np.average(xs, weights=weights))
    ry = float(y0 + np.average(ys, weights=weights))
    return (rx, ry)


def evaluate_reprojection_error(
    frame: np.ndarray,
    corners_px: Iterable[Iterable[float]],
    checkpoints_px: dict[str, tuple[float, float]] | None = None,
    search_radius: int = 12,
) -> dict:
    """Measure Homography reprojection accuracy on internal BWF court line intersections.

    If `checkpoints_px` is omitted, each known BWF intersection is projected onto `frame`
    and refined against the actual visible white-line pixels inside a small window.
    Reports errors in both pixels and real-world centimeters (cm).
    """
    H, H_inv = compute_homography(corners_px)
    details = []
    px_errors = []
    cm_errors = []

    for name, (xm, ym) in INTERNAL_CHECKPOINTS_M.items():
        proj_px = project_points(np.array([[xm, ym]], dtype=np.float32), H_inv)[0]
        if checkpoints_px is not None and name in checkpoints_px:
            obs_px = np.array(checkpoints_px[name], dtype=np.float32)
        else:
            obs_px = np.array(detect_white_line_centroid_near(frame, tuple(proj_px), search_radius=search_radius), dtype=np.float32)

        obs_m = project_points(obs_px.reshape(1, 2), H)[0]
        err_px = float(np.linalg.norm(obs_px - proj_px))
        err_cm = float(np.linalg.norm(obs_m - np.array([xm, ym])) * 100.0)
        px_errors.append(err_px)
        cm_errors.append(err_cm)
        details.append(
            {
                "name": name,
                "true_m": [round(xm, 3), round(ym, 3)],
                "projected_px": [round(float(proj_px[0]), 2), round(float(proj_px[1]), 2)],
                "observed_px": [round(float(obs_px[0]), 2), round(float(obs_px[1]), 2)],
                "projected_obs_m": [round(float(obs_m[0]), 3), round(float(obs_m[1]), 3)],
                "error_px": round(err_px, 2),
                "error_cm": round(err_cm, 2),
            }
        )

    return {
        "mean_error_px": round(float(np.mean(px_errors)), 2),
        "max_error_px": round(float(np.max(px_errors)), 2),
        "mean_error_cm": round(float(np.mean(cm_errors)), 2),
        "max_error_cm": round(float(np.max(cm_errors)), 2),
        "num_checkpoints": len(details),
        "checkpoints": details,
    }


def save_calibration(
    output_json: str | Path,
    corners_px: np.ndarray | list,
    frame_shape: tuple[int, int],
    video_name: str = "",
    metrics: dict | None = None,
) -> Path:
    """Save calibrated court corners and Homography matrix to JSON."""
    H, _ = compute_homography(corners_px)
    payload = {
        "video_name": video_name,
        "frame_width": int(frame_shape[1]),
        "frame_height": int(frame_shape[0]),
        "court_width_m": COURT_WIDTH_M,
        "court_length_m": COURT_LENGTH_M,
        "corner_order": ["TL", "TR", "BR", "BL"],
        "corners_px": [[round(float(x), 2), round(float(y), 2)] for x, y in corners_px],
        "homography_px_to_m": [[round(float(v), 10) for v in row] for row in H.tolist()],
    }
    if metrics is not None:
        payload["reprojection_metrics"] = metrics
    p = Path(output_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_calibration(json_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load corners_px, H (px->m), H_inv (m->px), and full metadata from JSON."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    corners_px = np.asarray(data["corners_px"], dtype=np.float32).reshape(4, 2)
    H, H_inv = compute_homography(corners_px)
    return corners_px, H, H_inv, data


def interactive_select_corners(frame: np.ndarray, initial_corners: np.ndarray | None = None) -> np.ndarray:
    """Interactive OpenCV window with 4x zoom loupe to pick [TL, TR, BR, BL] precisely."""
    labels = ["1: TL (far-left)", "2: TR (far-right)", "3: BR (near-right)", "4: BL (near-left)"]
    points: list[list[float]] = [] if initial_corners is None else []
    cursor = [frame.shape[1] // 2, frame.shape[0] // 2]
    win = "Court Calibration - Click TL, TR, BR, BL (r=reset, Enter=save, Esc=cancel)"

    def on_mouse(event, x, y, flags, param):
        cursor[0], cursor[1] = x, y
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([float(x), float(y)])

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    h, w = frame.shape[:2]

    while True:
        vis = frame.copy()
        if initial_corners is not None and len(points) == 0:
            vis = draw_bwf_overlay(vis, initial_corners, line_color=(180, 180, 0), thickness=1)

        for i, (px, py) in enumerate(points):
            cv2.circle(vis, (int(px), int(py)), 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(vis, str(i + 1), (int(px) + 8, int(py) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if len(points) == 4:
            vis = draw_bwf_overlay(vis, points, thickness=2)
            msg = "4 corners selected! Press ENTER to save or 'r' to reset."
        else:
            msg = f"Click corner {labels[len(points)]}  |  r=reset  Esc=cancel"

        cv2.putText(vis, msg, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, msg, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

        # 4x magnifier loupe near top-right corner
        cx, cy = cursor
        r = 25
        x0, x1 = max(0, cx - r), min(w, cx + r)
        y0, y1 = max(0, cy - r), min(h, cy + r)
        patch = frame[y0:y1, x0:x1]
        if patch.size > 0:
            loupe = cv2.resize(patch, (160, 160), interpolation=cv2.INTER_NEAREST)
            cv2.line(loupe, (80, 0), (80, 160), (0, 255, 0), 1)
            cv2.line(loupe, (0, 80), (160, 80), (0, 255, 0), 1)
            vis[12:172, w - 172:w - 12] = loupe
            cv2.rectangle(vis, (w - 172, 12), (w - 12, 172), (0, 255, 255), 2)

        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key in (13, 10) and len(points) == 4:
            cv2.destroyAllWindows()
            return np.array(points, dtype=np.float32)
        elif key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Calibration cancelled.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Badminton court calibration & Homography verification.")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--output-json", required=True, help="Output JSON config path")
    parser.add_argument("--verify-img", default=None, help="Output verification overlay image path")
    parser.add_argument("--interactive", action="store_true", help="Open GUI to manually pick 4 corners")
    parser.add_argument("--corners", default=None, help="Explicit corners JSON string '[[x,y],...]'")
    parser.add_argument("--frame-sec", type=float, default=10.0, help="Timestamp for verification frame")
    args = parser.parse_args()

    bg = compute_median_background(args.video, num_samples=30, max_sec=min(180.0, args.frame_sec + 120.0))
    if args.corners:
        corners = np.array(json.loads(args.corners), dtype=np.float32).reshape(4, 2)
    else:
        auto_c = auto_detect_court_corners(bg)
        corners = interactive_select_corners(bg, initial_corners=auto_c) if args.interactive else auto_c

    metrics = evaluate_reprojection_error(bg, corners)
    save_calibration(args.output_json, corners, bg.shape[:2], video_name=Path(args.video).name, metrics=metrics)
    print(f"Saved calibration -> {args.output_json}")
    print(f"Corners [TL, TR, BR, BL]: {corners.round(1).tolist()}")
    print(f"Reprojection error: mean={metrics['mean_error_px']} px ({metrics['mean_error_cm']} cm), max={metrics['max_error_cm']} cm")

    if args.verify_img:
        overlay = draw_bwf_overlay(bg, corners, thickness=2)
        write_image_safe(args.verify_img, overlay)
        print(f"Saved overlay -> {args.verify_img}")


if __name__ == "__main__":
    main()
