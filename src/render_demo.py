"""Render a polished < 2-minute demo video (`1280x720`, H.264 `yuv420p`) showcasing:
  0:00 - 0:10 : Title & 4-stage pipeline overview card
  0:10 - 0:22 : Court calibration & Homography reprojection verification
  0:22 - 0:42 : 1x real-time split-screen demo (custom YOLOv8n tracking + live 2D BWF minimap)
  0:42 - 1:22 : 15x fast-forward 10-minute accumulation (live clock 00:00 -> 10:00, growing heatmap)
  1:22 - 1:40 : Final 10-minute heatmaps, tactical chart & model metrics summary card

Total duration: 100 seconds (strictly < 120 seconds).
Uses PIL for crisp Vietnamese typography and ffmpeg pipe for universally playable H.264 encoding.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from ultralytics import YOLO

from court_calibration import (
    CENTER_X_M,
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    DOUBLES_LONG_SERVICE_INSET_M,
    NET_Y_M,
    SHORT_SERVICE_FROM_NET_M,
    SINGLES_INSET_M,
    draw_bwf_overlay,
    load_calibration,
    project_points,
)
from track_and_project import pair_feet_to_player

OUT_W, OUT_H, FPS = 1280, 720, 30


_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Pick and cache a clean system font with full Vietnamese Unicode support."""
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\tahomabd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\tahoma.ttf"]
    )
    font = ImageFont.load_default()
    for c in candidates:
        if Path(c).exists():
            font = ImageFont.truetype(c, size)
            break
    _FONT_CACHE[key] = font
    return font


def put_pil_text(bgr: np.ndarray, items: list[tuple[tuple[int, int], str, int, tuple[int, int, int], bool]]) -> np.ndarray:
    """Draw crisp Vietnamese Unicode text items onto a BGR OpenCV frame using Pillow."""
    pil_im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_im)
    for (x, y), text, size, rgb, bold in items:
        font = load_font(size, bold=bold)
        draw.text((x, y), text, font=font, fill=rgb)
    return cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font, fill) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw // 2, y), text, font=font, fill=fill)


def build_title_card() -> np.ndarray:
    img = Image.new("RGB", (OUT_W, OUT_H), (16, 42, 34))
    draw = ImageDraw.Draw(img)
    # Decorative subtle court geometry border
    draw.rectangle([38, 38, OUT_W - 38, OUT_H - 38], outline=(62, 142, 110), width=3)
    draw.rectangle([52, 52, OUT_W - 52, OUT_H - 52], outline=(245, 204, 86), width=1)

    draw_centered_text(draw, OUT_W // 2, 118, "BÀI TẬP CUỐI KỲ  •  THỊ GIÁC MÁY TÍNH", load_font(22, True), (255, 209, 102))
    draw_centered_text(draw, OUT_W // 2, 175, "HEATMAP VÙNG HOẠT ĐỘNG", load_font(52, True), (255, 255, 255))
    draw_centered_text(draw, OUT_W // 2, 240, "VẬN ĐỘNG VIÊN CẦU LÔNG", load_font(52, True), (118, 224, 174))
    draw_centered_text(
        draw,
        OUT_W // 2,
        320,
        "Kunlavut Vitidsarn (THA) vs Shi Yu Qi (CHN)  •  10 phút thi đấu thực tế",
        load_font(24, False),
        (215, 232, 225),
    )

    # 4-stage pipeline boxes
    steps = [
        ("1. HIỆU CHUẨN SÂN", "4 góc sân & Homography\n(6.10m × 13.40m)"),
        ("2. YOLOv8n FROM SCRATCH", "yolov8n.yaml (pretrained=False)\n2 lớp: player + feet"),
        ("3. CHIẾU TỌA ĐỘ", "Ánh xạ bàn chân\nvà xử lý đổi sân"),
        ("4. HEATMAP 10 PHÚT", "Gaussian KDE\nvà phân tích chiến thuật"),
    ]
    bw, bh, gap = 250, 118, 26
    total_w = 4 * bw + 3 * gap
    sx = (OUT_W - total_w) // 2
    sy = 415
    for i, (head, desc) in enumerate(steps):
        x0 = sx + i * (bw + gap)
        draw.rounded_rectangle([x0, sy, x0 + bw, sy + bh], radius=14, fill=(28, 68, 55), outline=(118, 224, 174), width=2)
        draw_centered_text(draw, x0 + bw // 2, sy + 18, head, load_font(18, True), (255, 209, 102))
        draw_centered_text(draw, x0 + bw // 2, sy + 52, desc, load_font(16, False), (235, 244, 240))
        if i < 3:
            ax = x0 + bw + 4
            ay = sy + bh // 2
            draw.polygon([(ax, ay - 8), (ax + 18, ay), (ax, ay + 8)], fill=(255, 209, 102))

    draw_centered_text(
        draw,
        OUT_W // 2,
        602,
        "Nhóm 4 sinh viên  •  PyTorch + Ultralytics YOLOv8n + OpenCV + SciPy",
        load_font(20, False),
        (175, 204, 194),
    )
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def build_calibration_card(verify_img_path: Path, homography_metrics: dict) -> np.ndarray:
    canvas = np.full((OUT_H, OUT_W, 3), (34, 42, 16), dtype=np.uint8)  # BGR
    data = np.fromfile(str(verify_img_path), dtype=np.uint8)
    ov = cv2.imdecode(data, cv2.IMREAD_COLOR)
    # Fit verification image on left side (880x495)
    target_w, target_h = 880, 495
    ov_r = cv2.resize(ov, (target_w, target_h), interpolation=cv2.INTER_AREA)
    canvas[115:115 + target_h, 36:36 + target_w] = ov_r
    cv2.rectangle(canvas, (35, 114), (36 + target_w, 115 + target_h), (118, 224, 174), 2)

    mean_cm = homography_metrics.get("mean_error_cm", 0.0)
    mean_px = homography_metrics.get("mean_error_px", 0.0)
    max_cm = homography_metrics.get("max_error_cm", 0.0)
    n_cp = homography_metrics.get("num_checkpoints", 10)

    canvas = put_pil_text(
        canvas,
        [
            ((36, 36), "BƯỚC 1: HIỆU CHUẨN 4 GÓC SÂN & MA TRẬN HOMOGRAPHY", 30, (255, 255, 255), True),
            ((36, 76), "Chiếu ngược toàn bộ vạch sân chuẩn BWF (6.10m × 13.40m) để kiểm chứng độ khớp", 19, (186, 220, 206), False),
            ((946, 145), "KÍCH THƯỚC CHUẨN BWF", 18, (255, 209, 102), True),
            ((946, 180), "• Rộng đôi: 6.10 m\n• Rộng đơn: 5.18 m\n• Dài sân: 13.40 m\n• Giao cầu ngắn: 1.98 m", 18, (235, 244, 240), False),
            ((946, 325), "SAI SỐ TÁI CHIẾU", 18, (255, 209, 102), True),
            ((946, 360), f"Trung bình: {mean_cm:.1f} cm\n({mean_px:.2f} px)", 22, (118, 224, 174), True),
            ((946, 430), f"Lớn nhất: {max_cm:.1f} cm\nSố điểm kiểm: {n_cp} giao điểm", 18, (235, 244, 240), False),
            ((946, 520), "Điểm đỏ = 4 góc ngoài\nVạch vàng = chuẩn BWF\nVạch xanh = đường lưới", 17, (195, 215, 208), False),
            ((36, 636), "Kiểm chứng: các vạch giao cầu ngắn, biên đơn và đường giữa khớp trực tiếp trên mặt sân thật.", 18, (215, 230, 222), False),
        ],
    )
    return canvas


def build_summary_card(panel_path: Path, model_metrics: dict, tac_stats: dict) -> np.ndarray:
    canvas = np.full((OUT_H, OUT_W, 3), (34, 42, 16), dtype=np.uint8)
    data = np.fromfile(str(panel_path), dtype=np.uint8)
    panel = cv2.imdecode(data, cv2.IMREAD_COLOR)
    ph, pw = panel.shape[:2]
    max_w, max_h = 1208, 410
    scale = min(max_w / pw, max_h / ph)
    nw, nh = int(pw * scale), int(ph * scale)
    pr = cv2.resize(panel, (nw, nh), interpolation=cv2.INTER_AREA)
    ox = (OUT_W - nw) // 2
    canvas[108:108 + nh, ox:ox + nw] = pr

    val_m = model_metrics.get("val_metrics", {})
    test_m = model_metrics.get("test_metrics", {})
    pc = val_m.get("per_class", {})
    p_ap = pc.get("player", {}).get("mAP50", 0.0)
    f_ap = pc.get("feet", {}).get("mAP50", 0.0)
    val_ap = val_m.get("mAP50", 0.0)
    test_ap = test_m.get("mAP50", 0.0)
    fps_val = model_metrics.get("inference_fps_cpu", model_metrics.get("inference_fps", 0.0))
    direct_pct = tac_stats.get("direct_feet_pct_overall", 0.0)
    total_pts = tac_stats.get("total_samples", 0)

    kpis = [
        ("mAP@50 (VAL / TEST)", f"{val_ap:.3f} / {test_ap:.3f}"),
        ("VAL PLAYER / FEET", f"{p_ap:.2f} / {f_ap:.2f}"),
        ("CHÂN TRỰC TIẾP", f"{direct_pct:.1f}%"),
        ("MẪU 10 PHÚT", f"{total_pts:,} điểm"),
        ("TỐC ĐỘ CPU", f"{fps_val:.1f} FPS"),
    ]
    bw, gap = 224, 22
    sx = (OUT_W - (5 * bw + 4 * gap)) // 2
    sy = 548
    img_pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw_centered_text(draw, OUT_W // 2, 26, "KẾT QUẢ TỔNG KẾT 10 PHÚT & ĐÁNH GIÁ MÔ HÌNH", load_font(30, True), (255, 255, 255))
    draw_centered_text(
        draw,
        OUT_W // 2,
        66,
        "Kiến trúc yolov8n.yaml train từ đầu (pretrained=False, 2 lớp: player + feet)  •  Không dùng MediaPipe",
        load_font(18, False),
        (186, 220, 206),
    )
    for i, (k, v) in enumerate(kpis):
        x0 = sx + i * (bw + gap)
        draw.rounded_rectangle([x0, sy, x0 + bw, sy + 92], radius=12, fill=(28, 68, 55), outline=(118, 224, 174), width=2)
        draw_centered_text(draw, x0 + bw // 2, sy + 14, k, load_font(14, True), (255, 209, 102))
        draw_centered_text(draw, x0 + bw // 2, sy + 43, v, load_font(23, True), (255, 255, 255))
    draw_centered_text(draw, OUT_W // 2, 662, "Cảm ơn thầy và các bạn đã theo dõi!", load_font(20, False), (205, 226, 218))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def _build_heatmap_luts() -> tuple[np.ndarray, np.ndarray]:
    """Build 256-entry BGR color LUT & alpha LUT matching generate_heatmap.py (D3 style)."""
    stops = [
        (0.00, (0.11, 0.42, 0.59, 0.00)),
        (0.10, (0.11, 0.42, 0.59, 0.00)),
        (0.14, (0.11, 0.42, 0.59, 0.85)),
        (0.38, (0.13, 0.69, 0.60, 0.88)),
        (0.54, (0.45, 0.76, 0.34, 0.90)),
        (0.72, (0.69, 0.73, 0.17, 0.91)),
        (0.89, (0.76, 0.41, 0.12, 0.93)),
        (1.00, (0.60, 0.16, 0.10, 0.95)),
    ]
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    r = np.interp(t, xs, [s[1][0] for s in stops])
    g = np.interp(t, xs, [s[1][1] for s in stops])
    b = np.interp(t, xs, [s[1][2] for s in stops])
    a = np.interp(t, xs, [s[1][3] for s in stops])
    bgr_lut = np.stack([b, g, r], axis=1) * 255.0
    return np.clip(bgr_lut, 0, 255).astype(np.uint8), a.astype(np.float32)


class MinimapRenderer:
    """Fast real-time 2D BWF court minimap with live cumulative heatmap (D3 style)."""

    def __init__(self, width: int = 380, height: int = 580) -> None:
        self.w = width
        self.h = height
        self.pad_x = 24
        self.pad_y = 22
        self.scale_x = (width - 2 * self.pad_x) / COURT_WIDTH_M
        self.scale_y = (height - 2 * self.pad_y) / COURT_LENGTH_M
        self.base_court = self._render_base_court()
        # High-resolution 5 cm accumulator grid matching static heatmap sharpness
        self.gh, self.gw = 268, 122
        self.accum = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.bgr_lut, self.alpha_lut = _build_heatmap_luts()

    def m_to_px(self, xm: float, ym: float) -> tuple[int, int]:
        px = int(round(self.pad_x + xm * self.scale_x))
        py = int(round(self.pad_y + ym * self.scale_y))
        return px, py

    def _render_base_court(self) -> np.ndarray:
        im = np.full((self.h, self.w, 3), (71, 112, 57), dtype=np.uint8)  # #397047 BGR
        tl = self.m_to_px(0.0, 0.0)
        br = self.m_to_px(COURT_WIDTH_M, COURT_LENGTH_M)
        cv2.rectangle(im, tl, br, (81, 126, 66), -1)  # #427e51 BGR
        white = (245, 247, 244)
        cv2.rectangle(im, tl, br, white, 2)
        for sx in (SINGLES_INSET_M, COURT_WIDTH_M - SINGLES_INSET_M):
            cv2.line(im, self.m_to_px(sx, 0), self.m_to_px(sx, COURT_LENGTH_M), white, 2)
        for sy in (
            DOUBLES_LONG_SERVICE_INSET_M,
            NET_Y_M - SHORT_SERVICE_FROM_NET_M,
            NET_Y_M + SHORT_SERVICE_FROM_NET_M,
            COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M,
        ):
            cv2.line(im, self.m_to_px(0, sy), self.m_to_px(COURT_WIDTH_M, sy), white, 2)
        cv2.line(im, self.m_to_px(CENTER_X_M, 0), self.m_to_px(CENTER_X_M, NET_Y_M - SHORT_SERVICE_FROM_NET_M), white, 2)
        cv2.line(im, self.m_to_px(CENTER_X_M, NET_Y_M + SHORT_SERVICE_FROM_NET_M), self.m_to_px(CENTER_X_M, COURT_LENGTH_M), white, 2)
        # Net bar (subtle warm gold)
        cv2.line(im, self.m_to_px(-0.18, NET_Y_M), self.m_to_px(COURT_WIDTH_M + 0.18, NET_Y_M), (102, 209, 255), 3)
        return im

    def add_point(self, xm: float, ym: float) -> None:
        gx = int(round((xm / COURT_WIDTH_M) * (self.gw - 1)))
        gy = int(round((ym / COURT_LENGTH_M) * (self.gh - 1)))
        if 0 <= gx < self.gw and 0 <= gy < self.gh:
            self.accum[gy, gx] += 1.0

    def render(self, current_markers: list[tuple[float, float, tuple[int, int, int], str]], trails: dict[str, list[tuple[float, float]]]) -> np.ndarray:
        canvas = self.base_court.copy()
        if self.accum.max() > 0:
            blurred = gaussian_filter(self.accum, sigma=2.2)  # 0.11m on 5cm cells
            mx = float(blurred.max())
            if mx > 0:
                norm = np.clip(blurred / mx, 0.0, 1.0) ** 0.42
                norm_u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
                heat_bgr = self.bgr_lut[norm_u8]
                alpha_map = self.alpha_lut[norm_u8]
                # Resize strictly onto the inner court rectangle
                inner_w = int(round(COURT_WIDTH_M * self.scale_x))
                inner_h = int(round(COURT_LENGTH_M * self.scale_y))
                heat_r = cv2.resize(heat_bgr, (inner_w, inner_h), interpolation=cv2.INTER_LINEAR)
                alpha_r = cv2.resize(alpha_map, (inner_w, inner_h), interpolation=cv2.INTER_LINEAR)[:, :, None]
                y0, x0 = self.pad_y, self.pad_x
                roi = canvas[y0:y0 + inner_h, x0:x0 + inner_w].astype(np.float32)
                blended = heat_r.astype(np.float32) * alpha_r + roi * (1.0 - alpha_r)
                canvas[y0:y0 + inner_h, x0:x0 + inner_w] = blended.astype(np.uint8)

                # Redraw crisp white court lines over heatmap
                white = (245, 247, 244)
                tl = self.m_to_px(0.0, 0.0)
                br = self.m_to_px(COURT_WIDTH_M, COURT_LENGTH_M)
                cv2.rectangle(canvas, tl, br, white, 2)
                for sx in (SINGLES_INSET_M, COURT_WIDTH_M - SINGLES_INSET_M):
                    cv2.line(canvas, self.m_to_px(sx, 0), self.m_to_px(sx, COURT_LENGTH_M), white, 1)
                for sy in (
                    DOUBLES_LONG_SERVICE_INSET_M,
                    NET_Y_M - SHORT_SERVICE_FROM_NET_M,
                    NET_Y_M + SHORT_SERVICE_FROM_NET_M,
                    COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M,
                ):
                    cv2.line(canvas, self.m_to_px(0, sy), self.m_to_px(COURT_WIDTH_M, sy), white, 1)
                cv2.line(canvas, self.m_to_px(CENTER_X_M, 0), self.m_to_px(CENTER_X_M, NET_Y_M - SHORT_SERVICE_FROM_NET_M), white, 1)
                cv2.line(canvas, self.m_to_px(CENTER_X_M, NET_Y_M + SHORT_SERVICE_FROM_NET_M), self.m_to_px(CENTER_X_M, COURT_LENGTH_M), white, 1)
                cv2.line(canvas, self.m_to_px(-0.18, NET_Y_M), self.m_to_px(COURT_WIDTH_M + 0.18, NET_Y_M), (102, 209, 255), 3)

        # Draw recent trails
        for name, pts in trails.items():
            if len(pts) >= 2:
                col = (80, 90, 255) if "Kunlavut" in name else (255, 220, 80)
                for i in range(1, len(pts)):
                    p1 = self.m_to_px(pts[i - 1][0], pts[i - 1][1])
                    p2 = self.m_to_px(pts[i][0], pts[i][1])
                    cv2.line(canvas, p1, p2, col, 2, cv2.LINE_AA)

        # Draw current player markers
        for xm, ym, col_bgr, tag in current_markers:
            pt = self.m_to_px(xm, ym)
            cv2.circle(canvas, pt, 8, col_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 10, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, tag, (min(self.w - 42, pt[0] + 10), max(18, pt[1] + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, tag, (min(self.w - 42, pt[0] + 10), max(18, pt[1] + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas


def compose_split_frame(
    video_panel: np.ndarray,
    minimap_img: np.ndarray,
    mode_label: str,
    match_time_sec: float,
    total_samples: int,
    swap_active: bool,
) -> np.ndarray:
    """Compose a clean 1280x720 split-screen dashboard frame."""
    canvas = np.full((OUT_H, OUT_W, 3), (34, 42, 16), dtype=np.uint8)
    # Left video panel: 832x468 at (28, 118)
    vw, vh = 832, 468
    vp = cv2.resize(video_panel, (vw, vh), interpolation=cv2.INTER_AREA)
    canvas[118:118 + vh, 28:28 + vw] = vp
    cv2.rectangle(canvas, (27, 117), (28 + vw, 118 + vh), (118, 224, 174), 2)

    # Right minimap panel: 368x562 at (884, 96)
    mm = cv2.resize(minimap_img, (368, 562), interpolation=cv2.INTER_AREA)
    canvas[96:96 + 562, 884:884 + 368] = mm
    cv2.rectangle(canvas, (883, 95), (884 + 368, 96 + 562), (118, 224, 174), 2)

    # Progress bar along bottom of left video panel (0 -> 600s)
    prog = float(np.clip(match_time_sec / 600.0, 0.0, 1.0))
    bx0, by0, bx1, by1 = 28, 616, 28 + vw, 632
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (55, 72, 60), -1)
    cv2.rectangle(canvas, (bx0, by0), (bx0 + int((bx1 - bx0) * prog), by1), (118, 224, 174), -1)
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (190, 215, 200), 1)

    mm_s, ss_s = divmod(int(min(600, max(0, match_time_sec))), 60)
    swap_note = "  •  [Đã đổi sân Set 2]" if swap_active else "  •  [Set 1]"

    canvas = put_pil_text(
        canvas,
        [
            ((28, 24), "DEMO TRỰC TIẾP: PHÁT HIỆN BÀN CHÂN & HEATMAP 10 PHÚT", 27, (255, 255, 255), True),
            ((28, 62), f"{mode_label}  •  Kunlavut (KV) vs Shi Yu Qi (SYQ){swap_note}", 18, (255, 209, 102), False),
            ((892, 62), "SÂN 2D CHUẨN BWF (TÍCH LŨY)", 17, (186, 220, 206), True),
            ((28, 646), f"Thời gian trận đấu: {mm_s:02d}:{ss_s:02d} / 10:00    |    Điểm tọa độ đã tích lũy: {total_samples:,}", 19, (235, 244, 240), True),
            ((28, 678), "Hộp đỏ = player   •   Hộp xanh lá = feet   •   Chấm xanh lá = điểm chạm đất chiếu qua Homography", 15, (182, 208, 196), False),
            ((902, 668), "KV (đỏ)  •  SYQ (xanh dương)  •  Lưới (vàng)", 14, (205, 226, 218), False),
        ],
    )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Render < 2-minute demo video (1280x720 H.264).")
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--verify-img", required=True)
    parser.add_argument("--panel-img", required=True)
    parser.add_argument("--model-metrics", required=True)
    parser.add_argument("--tactical-stats", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--swap-time", type=float, default=462.0)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    corners_px, H, H_inv, calib_data = load_calibration(args.calibration)
    hom_metrics = calib_data.get("reprojection_metrics", {})
    model_metrics = json.loads(Path(args.model_metrics).read_text(encoding="utf-8"))
    tac_stats = json.loads(Path(args.tactical_stats).read_text(encoding="utf-8"))
    df = pd.read_csv(args.csv).sort_values(["time_sec", "half"]).reset_index(drop=True)

    # Open ffmpeg stdin pipe for crisp H.264 yuv420p MP4
    cmd = [
        args.ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{OUT_W}x{OUT_H}", "-pix_fmt", "bgr24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    def write_frame(bgr_frame: np.ndarray) -> None:
        proc.stdin.write(bgr_frame.tobytes())

    def write_static_card(card: np.ndarray, seconds: float) -> None:
        n_frames = int(round(seconds * FPS))
        for _ in range(n_frames):
            write_frame(card)

    print("1/5 Writing title card (10s)...")
    write_static_card(build_title_card(), 10.0)

    print("2/5 Writing calibration card (12s)...")
    write_static_card(build_calibration_card(Path(args.verify_img), hom_metrics), 12.0)

    # 3/5: 1x real-time split-screen demo (20s -> 600 frames)
    print("3/5 Rendering 20s real-time tracking segment (1x)...")
    model = YOLO(str(args.weights))
    names = {int(k): str(v) for k, v in model.names.items()}
    p_ids = {k for k, v in names.items() if v.lower() == "player"} or {0}
    f_ids = {k for k, v in names.items() if v.lower() == "feet"} or {1}

    cap = cv2.VideoCapture(str(args.video))
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    minimap = MinimapRenderer()
    trails: dict[str, list[tuple[float, float]]] = {"Kunlavut Vitidsarn": [], "Shi Yu Qi": []}
    total_pts = 0

    # Start real-time demo at t=15s (active rally)
    rt_start = 15.0
    rt_duration = 20.0
    rt_frames = int(round(rt_duration * FPS))
    # Single cursor over positions_10min.csv so pre-seed, 1x demo, and 15x fast-forward
    # stay 100% synchronized and finish at the exact CSV count (5,836 points).
    row_ptr = 0
    n_all_rows = len(df)
    while row_ptr < n_all_rows and float(df.iloc[row_ptr]["time_sec"]) < rt_start:
        r = df.iloc[row_ptr]
        minimap.add_point(float(r["x_m"]), float(r["y_m"]))
        total_pts += 1
        row_ptr += 1

    # Run detection every 4th video frame sequentially for live bounding boxes on left panel
    # (zero AV1 random seeking!), while heatmap points & counter advance strictly from CSV.
    last_tracked = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(rt_start * vid_fps))
    cur_t = rt_start
    for i in range(rt_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        cur_t = rt_start + i / vid_fps
        while row_ptr < n_all_rows and float(df.iloc[row_ptr]["time_sec"]) <= cur_t:
            r = df.iloc[row_ptr]
            xm, ym = float(r["x_m"]), float(r["y_m"])
            minimap.add_point(xm, ym)
            total_pts += 1
            pname = str(r["player_name"])
            tr = trails[pname]
            if tr and np.hypot(xm - tr[-1][0], ym - tr[-1][1]) > 1.5:
                tr.clear()
            tr.append((xm, ym))
            if len(tr) > 12:
                tr.pop(0)
            row_ptr += 1

        if i % 4 == 0:
            res = model.predict(frame, imgsz=args.imgsz, conf=0.25, verbose=False)[0]
            p_cands, f_cands = [], []
            if res.boxes is not None:
                for b in res.boxes:
                    cid = int(b.cls[0].cpu().numpy())
                    conf = float(b.conf[0].cpu().numpy())
                    xyxy = tuple(float(v) for v in b.xyxy[0].cpu().numpy())
                    if cid in p_ids and conf >= 0.35:
                        p_cands.append((xyxy, conf))
                    elif cid in f_ids and conf >= 0.25:
                        f_cands.append((xyxy, conf))
            used: set[int] = set()
            tracked = []
            far_b = near_b = None
            p_cands.sort(key=lambda t: t[1], reverse=True)
            for pb, pc in p_cands:
                fi, fb, fc = pair_feet_to_player(pb, f_cands, used)
                if fb is not None and fi is not None:
                    u, v = 0.5 * (fb[0] + fb[2]), fb[3]
                else:
                    u, v = 0.5 * (pb[0] + pb[2]), pb[3] - 0.02 * (pb[3] - pb[1])
                xm, ym = project_points(np.array([[u, v]], dtype=np.float32), H)[0]
                if not (-0.8 <= xm <= COURT_WIDTH_M + 0.8 and -0.8 <= ym <= COURT_LENGTH_M + 0.8):
                    continue
                if fi is not None:
                    used.add(fi)
                item = {"pb": pb, "fb": fb, "u": u, "v": v, "x": float(xm), "y": float(ym)}
                if ym < NET_Y_M and far_b is None:
                    item["name"] = "Shi Yu Qi"
                    far_b = item
                elif ym >= NET_Y_M and near_b is None:
                    item["name"] = "Kunlavut Vitidsarn"
                    near_b = item
            tracked = [x for x in (far_b, near_b) if x is not None]
            last_tracked = tracked

        vis = frame.copy()
        ov_line = draw_bwf_overlay(vis, corners_px, H_inv=H_inv, line_color=(255, 255, 160), thickness=1, draw_labels=False)
        vis = cv2.addWeighted(ov_line, 0.30, vis, 0.70, 0)
        markers = []
        for item in last_tracked:
            px1, py1, px2, py2 = [int(round(x)) for x in item["pb"]]
            cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 0, 255), 2)
            if item["fb"] is not None:
                fx1, fy1, fx2, fy2 = [int(round(x)) for x in item["fb"]]
                cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
            cv2.circle(vis, (int(item["u"]), int(item["v"])), 5, (0, 255, 0), -1, cv2.LINE_AA)
            tag = "KV" if "Kunlavut" in item["name"] else "SYQ"
            col = (80, 90, 255) if tag == "KV" else (255, 220, 80)
            markers.append((item["x"], item["y"], col, tag))

        mm_img = minimap.render(markers, trails)
        dash = compose_split_frame(vis, mm_img, "PHÁT THỰC TẾ 1x", cur_t, total_pts, cur_t >= args.swap_time)
        write_frame(dash)

    # 4/5: 15x fast-forward accumulation from 0:35 -> 10:00 (38 seconds -> 1140 frames!)
    print("4/5 Rendering 38s fast-forward 10-minute accumulation (00:35 -> 10:00)...")
    ff_start = 35.0
    ff_end = 600.0
    ff_seconds = 38.0
    ff_frames = int(round(ff_seconds * FPS))
    trails = {"Kunlavut Vitidsarn": [], "Shi Yu Qi": []}

    # Sequential pass with cap.grab()/cap.retrieve() (10x faster than AV1 seeking!)
    last_vid_panel = np.zeros((468, 832, 3), dtype=np.uint8)
    cur_f = int(round((rt_start + rt_frames / vid_fps) * vid_fps))
    for i in range(ff_frames):
        sim_t = ff_start + (i / max(1, ff_frames - 1)) * (ff_end - ff_start)
        markers = []
        latest_by_player: dict[str, tuple[float, float, float, float, int]] = {}
        while row_ptr < n_all_rows and float(df.iloc[row_ptr]["time_sec"]) <= sim_t:
            r = df.iloc[row_ptr]
            xm, ym = float(r["x_m"]), float(r["y_m"])
            minimap.add_point(xm, ym)
            total_pts += 1
            pname = str(r["player_name"])
            tr = trails[pname]
            if tr and np.hypot(xm - tr[-1][0], ym - tr[-1][1]) > 1.6:
                tr.clear()
            tr.append((xm, ym))
            if len(tr) > 10:
                tr.pop(0)
            latest_by_player[pname] = (xm, ym, float(r["foot_u"]), float(r["foot_v"]), int(r["frame_idx"]))
            row_ptr += 1

        for pname, (xm, ym, _, _, _) in latest_by_player.items():
            tag = "KV" if "Kunlavut" in pname else "SYQ"
            col = (80, 90, 255) if tag == "KV" else (255, 220, 80)
            markers.append((xm, ym, col, tag))

        if i % 6 == 0:
            target_f = int(round(sim_t * vid_fps))
            while cur_f < target_f:
                if not cap.grab():
                    break
                cur_f += 1
            ok, raw_f = cap.retrieve()
            if ok and raw_f is not None:
                ov_l = draw_bwf_overlay(raw_f, corners_px, H_inv=H_inv, line_color=(255, 255, 160), thickness=1, draw_labels=False)
                vis = cv2.addWeighted(ov_l, 0.25, raw_f, 0.75, 0)
                for pname, (xm, ym, u, v, _) in latest_by_player.items():
                    col = (80, 90, 255) if "Kunlavut" in pname else (255, 220, 80)
                    cv2.circle(vis, (int(round(u)), int(round(v))), 7, col, -1, cv2.LINE_AA)
                    cv2.circle(vis, (int(round(u)), int(round(v))), 9, (255, 255, 255), 2, cv2.LINE_AA)
                last_vid_panel = vis

        mm_img = minimap.render(markers, trails)
        dash = compose_split_frame(last_vid_panel, mm_img, "TUA NHANH 15x TÍCH LŨY 10 PHÚT", sim_t, total_pts, sim_t >= args.swap_time)
        write_frame(dash)
        if i % 300 == 0:
            print(f"  fast-forward frame {i}/{ff_frames} (sim_t={sim_t:.1f}s, pts={total_pts})", flush=True)

    cap.release()

    # 5/5: Final summary card (20s -> total 10+12+20+38+20 = 100s < 120s!)
    print("5/5 Writing final summary card (20s)...")
    write_static_card(build_summary_card(Path(args.panel_img), model_metrics, tac_stats), 20.0)

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed (exit {ret}):\n{stderr[-1500:]}")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"DONE! Rendered demo video -> {out_path} ({size_mb:.2f} MB, 100.0s, 1280x720 H.264)")


if __name__ == "__main__":
    main()
