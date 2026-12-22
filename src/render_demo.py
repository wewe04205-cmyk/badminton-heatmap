"""Render a polished < 2-minute demo video (`1280x720`, H.264 `yuv420p`) showcasing:
  0:00 - 0:10 : Title & 4-stage pipeline overview card
  0:10 - 0:22 : Court calibration & Homography reprojection verification
  0:22 - 0:42 : 1x real-time split-screen demo (custom YOLOv8n tracking + live 2D BWF minimap)
  0:42 - 1:20 : 15x fast-forward 10-minute accumulation (00:35 -> 10:00, growing heatmap)
  1:20 - 1:40 : Final 10-minute heatmaps, tracking crop & model metrics summary card

Total duration: 100 seconds (strictly < 120 seconds).
Uses Segoe UI via Pillow for crisp Vietnamese typography, rounded broadcast cards/pills,
and ffmpeg pipe for universally playable H.264 encoding.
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

# Unified broadcast dark-emerald palette
BG_RGB = (15, 38, 30)
BG_BGR = (30, 38, 15)
CARD_BG_RGB = (24, 58, 46)
CARD_BORDER_RGB = (82, 168, 132)
MINT_RGB = (118, 224, 174)
GOLD_RGB = (255, 209, 102)
TEXT_RGB = (240, 247, 244)
SUB_RGB = (182, 214, 200)
KV_BADGE_RGB = (215, 58, 58)
SYQ_BADGE_RGB = (36, 132, 215)
KV_DOT_BGR = (58, 58, 215)
SYQ_DOT_BGR = (215, 132, 36)

_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load and cache Segoe UI (best Vietnamese diacritic shaping on Windows)."""
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\tahomabd.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    font = ImageFont.load_default()
    for c in candidates:
        if Path(c).exists():
            font = ImageFont.truetype(c, size)
            break
    _FONT_CACHE[key] = font
    return font


def fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    start_size: int,
    min_size: int = 11,
    bold: bool = False,
) -> ImageFont.FreeTypeFont:
    """Shrink font size by 1px until `text` strictly fits within `max_width`."""
    for sz in range(start_size, min_size - 1, -1):
        font = load_font(sz, bold=bold)
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            return font
    return load_font(min_size, bold=bold)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    anchor: str = "mm",
    spacing: int = 6,
) -> None:
    """Draw single-line or multi-line text strictly centered on `(cx, cy)`."""
    if "\n" in text:
        draw.multiline_text((cx, cy), text, font=font, fill=fill, anchor=anchor, align="center", spacing=spacing)
    else:
        draw.text((cx, cy), text, font=font, fill=fill, anchor=anchor)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int] | None = None,
    pad_x: int = 14,
    pad_y: int = 6,
) -> tuple[int, int, int, int]:
    """Draw a rounded pill badge centered at `(cx, cy)` and return its box `(x0, y0, x1, y1)`."""
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    bw = tw + 2 * pad_x
    bh = th + 2 * pad_y
    x0 = int(round(cx - bw / 2))
    y0 = int(round(cy - bh / 2))
    x1 = x0 + int(round(bw))
    y1 = y0 + int(round(bh))
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=bh // 2,
        fill=bg_rgb,
        outline=border_rgb,
        width=1 if border_rgb else 0,
    )
    draw.text((cx, cy), text, font=font, fill=fg_rgb, anchor="mm")
    return (x0, y0, x1, y1)


def draw_pill_left(
    draw: ImageDraw.ImageDraw,
    x0: int,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int] | None = None,
    pad_x: int = 12,
    pad_y: int = 5,
) -> int:
    """Draw a rounded pill starting at left edge `x0` centered vertically at `cy`, returning `x1`."""
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    bw = tw + 2 * pad_x
    bh = th + 2 * pad_y
    y0 = int(round(cy - bh / 2))
    x1 = x0 + int(round(bw))
    y1 = y0 + int(round(bh))
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=bh // 2,
        fill=bg_rgb,
        outline=border_rgb,
        width=1 if border_rgb else 0,
    )
    draw.text((x0 + bw / 2, cy), text, font=font, fill=fg_rgb, anchor="mm")
    return x1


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


_HEAT_BGR_LUT, _HEAT_ALPHA_LUT = _build_heatmap_luts()


def build_title_card() -> np.ndarray:
    img = Image.new("RGB", (OUT_W, OUT_H), BG_RGB)
    draw = ImageDraw.Draw(img)
    # Clean framed court-inspired border
    draw.rounded_rectangle([32, 32, OUT_W - 32, OUT_H - 32], radius=16, outline=(56, 132, 102), width=2)
    draw.rounded_rectangle([44, 44, OUT_W - 44, OUT_H - 44], radius=12, outline=(245, 204, 86), width=1)

    draw_pill(
        draw,
        OUT_W // 2,
        104,
        "BÀI TẬP CUỐI KỲ  •  THỊ GIÁC MÁY TÍNH",
        load_font(17, True),
        bg_rgb=(32, 74, 58),
        fg_rgb=GOLD_RGB,
        border_rgb=GOLD_RGB,
        pad_x=22,
        pad_y=9,
    )

    draw_centered_text(draw, OUT_W // 2, 192, "HEATMAP VÙNG HOẠT ĐỘNG", load_font(50, True), (255, 255, 255))
    draw_centered_text(draw, OUT_W // 2, 256, "VẬN ĐỘNG VIÊN CẦU LÔNG", load_font(50, True), MINT_RGB)
    draw_centered_text(
        draw,
        OUT_W // 2,
        322,
        "Kunlavut Vitidsarn (THA) vs Shi Yu Qi (CHN)  •  10 phút thi đấu thực tế",
        load_font(22, False),
        (216, 234, 226),
    )

    # 4 spacious pipeline cards centered cleanly
    steps = [
        ("1. HIỆU CHUẨN SÂN", "4 góc sân & Homography\n(6.10 m × 13.40 m)"),
        ("2. YOLOv8n TỪ ĐẦU", "yolov8n.yaml (pretrained=False)\n2 lớp: player + feet"),
        ("3. CHIẾU TỌA ĐỘ", "Ánh xạ điểm bàn chân\nvà tự động đổi sân"),
        ("4. HEATMAP 10 PHÚT", "Gaussian KDE (σ = 0.11 m)\nvà phân tích chiến thuật"),
    ]
    bw, bh, gap = 264, 128, 24
    total_w = 4 * bw + 3 * gap
    sx = (OUT_W - total_w) // 2
    sy = 398
    for i, (head, desc) in enumerate(steps):
        x0 = sx + i * (bw + gap)
        cx = x0 + bw / 2
        draw.rounded_rectangle([x0, sy, x0 + bw, sy + bh], radius=14, fill=CARD_BG_RGB, outline=CARD_BORDER_RGB, width=2)
        h_font = fit_font(draw, head, max_width=bw - 26, start_size=18, min_size=14, bold=True)
        draw_centered_text(draw, cx, sy + 34, head, h_font, GOLD_RGB)
        draw.line([(x0 + 26, sy + 56), (x0 + bw - 26, sy + 56)], fill=(60, 124, 98), width=1)
        draw_centered_text(draw, cx, sy + 90, desc, load_font(15, False), TEXT_RGB, spacing=6)
        if i < 3:
            ax = x0 + bw + 4
            ay = sy + bh // 2
            draw.polygon([(ax, ay - 7), (ax + 16, ay), (ax, ay + 7)], fill=GOLD_RGB)

    draw_centered_text(
        draw,
        OUT_W // 2,
        594,
        "Trường ĐH Công nghệ Kỹ thuật TP.HCM  •  GVHD: Bùi Hà Đức  •  Nhóm 4 sinh viên",
        load_font(19, True),
        (220, 234, 228),
    )
    draw_centered_text(
        draw,
        OUT_W // 2,
        628,
        "PyTorch  •  YOLOv8n (From Scratch)  •  OpenCV  •  SciPy  •  Không dùng MediaPipe",
        load_font(15, False),
        (155, 192, 177),
    )
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def build_calibration_card(verify_img_path: Path, homography_metrics: dict) -> np.ndarray:
    img = Image.new("RGB", (OUT_W, OUT_H), BG_RGB)
    draw = ImageDraw.Draw(img)

    # Header
    draw.text((36, 26), "BƯỚC 1: HIỆU CHUẨN 4 GÓC SÂN & MA TRẬN HOMOGRAPHY", font=load_font(28, True), fill=(255, 255, 255))
    draw.text(
        (36, 68),
        "Chiếu ngược toàn bộ vạch sân chuẩn BWF (6.10 m × 13.40 m) để kiểm chứng độ khớp sub-pixel",
        font=load_font(17, False),
        fill=SUB_RGB,
    )

    # Left verification image (864x486 at (36, 114))
    data = np.fromfile(str(verify_img_path), dtype=np.uint8)
    ov = cv2.imdecode(data, cv2.IMREAD_COLOR)
    target_w, target_h = 864, 486
    ov_rgb = cv2.cvtColor(cv2.resize(ov, (target_w, target_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    img.paste(Image.fromarray(ov_rgb), (36, 114))
    draw.rectangle([35, 113, 36 + target_w, 114 + target_h], outline=CARD_BORDER_RGB, width=2)

    # Right sidebar: 3 crisp rounded info cards (x=924..1244, w=320)
    sx0, sx1 = 924, 1244
    sw = sx1 - sx0
    mean_cm = homography_metrics.get("mean_error_cm", 0.0)
    mean_px = homography_metrics.get("mean_error_px", 0.0)
    max_cm = homography_metrics.get("max_error_cm", 0.0)
    n_cp = homography_metrics.get("num_checkpoints", 10)
    cross_errs = [c["error_cm"] for c in homography_metrics.get("checkpoints", []) if c.get("error_cm", 99) < 5.0]
    cross_txt = f"{len(cross_errs)}/{n_cp} điểm chữ thập: {min(cross_errs):.2f} – {max(cross_errs):.2f} cm" if cross_errs else f"Lớn nhất: {max_cm:.2f} cm"

    # Card 1: BWF dimensions
    draw.rounded_rectangle([sx0, 114, sx1, 268], radius=12, fill=CARD_BG_RGB, outline=CARD_BORDER_RGB, width=2)
    draw.text((sx0 + 18, 128), "KÍCH THƯỚC CHUẨN BWF", font=load_font(15, True), fill=GOLD_RGB)
    draw.line([(sx0 + 18, 155), (sx1 - 18, 155)], fill=(60, 124, 98), width=1)
    dim_rows = [
        ("Chiều rộng đôi", "6.10 m"),
        ("Chiều rộng đơn", "5.18 m"),
        ("Chiều dài sân", "13.40 m"),
        ("Giao cầu ngắn", "1.98 m"),
    ]
    for idx, (k, v) in enumerate(dim_rows):
        ry = 166 + idx * 24
        draw.text((sx0 + 18, ry), f"• {k}", font=load_font(15, False), fill=TEXT_RGB)
        draw.text((sx1 - 18, ry + 10), v, font=load_font(15, True), fill=MINT_RGB, anchor="rm")

    # Card 2: Reprojection error
    draw.rounded_rectangle([sx0, 284, sx1, 456], radius=12, fill=CARD_BG_RGB, outline=CARD_BORDER_RGB, width=2)
    draw.text((sx0 + 18, 298), "SAI SỐ TÁI CHIẾU HOMOGRAPHY", font=load_font(15, True), fill=GOLD_RGB)
    draw.line([(sx0 + 18, 325), (sx1 - 18, 325)], fill=(60, 124, 98), width=1)
    err_str = f"{mean_cm:.2f} cm  ({mean_px:.2f} px)"
    err_font = fit_font(draw, err_str, max_width=sw - 32, start_size=24, min_size=18, bold=True)
    draw_centered_text(draw, (sx0 + sx1) / 2, 358, err_str, err_font, MINT_RGB)
    draw_centered_text(draw, (sx0 + sx1) / 2, 386, "Trung bình toàn sân", load_font(13, False), SUB_RGB)
    draw.text((sx0 + 18, 405), f"• Số điểm kiểm: {n_cp} giao điểm BWF", font=load_font(14, False), fill=TEXT_RGB)
    draw.text((sx0 + 18, 427), f"• {cross_txt}", font=load_font(14, False), fill=TEXT_RGB)

    # Card 3: Color legend with actual swatches
    draw.rounded_rectangle([sx0, 472, sx1, 600], radius=12, fill=CARD_BG_RGB, outline=CARD_BORDER_RGB, width=2)
    draw.text((sx0 + 18, 486), "CHÚ THÍCH HIỂN THỊ", font=load_font(15, True), fill=GOLD_RGB)
    draw.line([(sx0 + 18, 513), (sx1 - 18, 513)], fill=(60, 124, 98), width=1)
    swatches = [
        ("dot", (225, 65, 65), "4 góc ngoài sân (TL, TR, BR, BL)"),
        ("line", (255, 232, 60), "Vạch sân chiếu ngược chuẩn BWF"),
        ("line", (60, 195, 255), "Đường lưới giữa sân (Y = 6.70 m)"),
    ]
    for idx, (kind, col, txt) in enumerate(swatches):
        ry = 532 + idx * 24
        if kind == "dot":
            draw.ellipse([sx0 + 19, ry - 6, sx0 + 31, ry + 6], fill=col, outline=(255, 255, 255), width=1)
        else:
            draw.line([(sx0 + 18, ry), (sx0 + 34, ry)], fill=col, width=4)
        draw.text((sx0 + 44, ry), txt, font=load_font(14, False), fill=TEXT_RGB, anchor="lm")

    # Bottom caption strip aligned under the image & sidebar
    draw.rounded_rectangle([36, 622, 1244, 672], radius=10, fill=(21, 50, 40), outline=(58, 120, 96), width=1)
    draw_centered_text(
        draw,
        OUT_W // 2,
        647,
        "Kiểm chứng trực quan: các vạch giao cầu ngắn, biên đơn và đường giữa sân trùng khớp trực tiếp trên mặt sân thật.",
        load_font(16, False),
        (220, 236, 229),
    )
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _render_half_court_heatmap_pil(
    xs: np.ndarray,
    ys: np.ndarray,
    width: int,
    height: int,
    sigma_m: float = 0.11,
    gamma: float = 0.42,
) -> Image.Image:
    """Render a crisp D3-style half-court BWF heatmap as a PIL RGB Image."""
    im = np.full((height, width, 3), (71, 112, 57), dtype=np.uint8)  # #397047 BGR
    pad_x = 18
    pad_y = 14
    sx = (width - 2 * pad_x) / COURT_WIDTH_M
    sy = (height - 2 * pad_y) / (COURT_LENGTH_M - NET_Y_M)

    def m_to_px(xm: float, ym: float) -> tuple[int, int]:
        return int(round(pad_x + xm * sx)), int(round(pad_y + (ym - NET_Y_M) * sy))

    tl = m_to_px(0.0, NET_Y_M)
    br = m_to_px(COURT_WIDTH_M, COURT_LENGTH_M)
    cv2.rectangle(im, tl, br, (81, 126, 66), -1)  # #427e51 BGR

    # Fine density grid matching generate_heatmap.py (D3)
    x0, x1 = -0.30, COURT_WIDTH_M + 0.30
    y0, y1 = NET_Y_M - 0.25, COURT_LENGTH_M + 0.25
    bx, by = 220, 240
    H, _, _ = np.histogram2d(xs, ys, bins=[bx, by], range=[[x0, x1], [y0, y1]])
    dx = (x1 - x0) / bx
    dy = (y1 - y0) / by
    grid = gaussian_filter(H.T, sigma=(sigma_m / dy, sigma_m / dx))
    mx = float(grid.max())
    if mx > 0:
        norm = np.clip(grid / mx, 0.0, 1.0) ** gamma
        norm_u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
        heat_bgr = _HEAT_BGR_LUT[norm_u8]
        alpha_map = _HEAT_ALPHA_LUT[norm_u8]
        gx0, gy0 = max(0, m_to_px(x0, y0)[0]), max(0, m_to_px(x0, y0)[1])
        gx1, gy1 = min(width, m_to_px(x1, y1)[0]), min(height, m_to_px(x1, y1)[1])
        rw, rh = max(1, gx1 - gx0), max(1, gy1 - gy0)
        heat_r = cv2.resize(heat_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        alpha_r = cv2.resize(alpha_map, (rw, rh), interpolation=cv2.INTER_LINEAR)[:, :, None]
        roi = im[gy0:gy1, gx0:gx1].astype(np.float32)
        im[gy0:gy1, gx0:gx1] = np.clip(heat_r.astype(np.float32) * alpha_r + roi * (1.0 - alpha_r), 0, 255).astype(np.uint8)

    # Crisp white BWF lines over heatmap
    white = (244, 247, 245)
    cv2.rectangle(im, tl, br, white, 2)
    for sx_m in (SINGLES_INSET_M, COURT_WIDTH_M - SINGLES_INSET_M):
        cv2.line(im, m_to_px(sx_m, NET_Y_M), m_to_px(sx_m, COURT_LENGTH_M), white, 1)
    ss = NET_Y_M + SHORT_SERVICE_FROM_NET_M
    dl = COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M
    cv2.line(im, m_to_px(0, ss), m_to_px(COURT_WIDTH_M, ss), white, 1)
    cv2.line(im, m_to_px(0, dl), m_to_px(COURT_WIDTH_M, dl), white, 1)
    cv2.line(im, m_to_px(CENTER_X_M, ss), m_to_px(CENTER_X_M, COURT_LENGTH_M), white, 1)
    cv2.line(im, m_to_px(-0.08, NET_Y_M), m_to_px(COURT_WIDTH_M + 0.08, NET_Y_M), (235, 241, 232), 3)
    return Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))


def build_summary_card(
    sample_frame_path: Path | None,
    df: pd.DataFrame,
    model_metrics: dict,
    tac_stats: dict,
    panel_fallback: Path | None = None,
) -> np.ndarray:
    """Unified dark-emerald summary slide with zoomed tracking crop, D3 heatmaps & centered KPIs."""
    img = Image.new("RGB", (OUT_W, OUT_H), BG_RGB)
    draw = ImageDraw.Draw(img)

    draw_centered_text(draw, OUT_W // 2, 42, "KẾT QUẢ TỔNG KẾT 10 PHÚT & ĐÁNH GIÁ MÔ HÌNH", load_font(29, True), (255, 255, 255))
    draw_centered_text(
        draw,
        OUT_W // 2,
        78,
        "Kiến trúc yolov8n.yaml huấn luyện từ đầu (pretrained=False, 2 lớp: player + feet)  •  Không dùng MediaPipe",
        load_font(16, False),
        SUB_RGB,
    )

    cy0, cy1 = 110, 514
    card_h = cy1 - cy0

    # --- Card 1: Zoomed tracking court crop (x=28..516, w=488) ---
    c1x0, c1x1 = 28, 516
    draw.rounded_rectangle([c1x0, cy0, c1x1, cy1], radius=14, fill=CARD_BG_RGB, outline=CARD_BORDER_RGB, width=2)
    draw_centered_text(draw, (c1x0 + c1x1) / 2, cy0 + 26, "1. PHÁT HIỆN VĐV & BÀN CHÂN (YOLOv8n)", load_font(14, True), GOLD_RGB)
    if sample_frame_path and sample_frame_path.exists():
        data = np.fromfile(str(sample_frame_path), dtype=np.uint8)
        sf = cv2.imdecode(data, cv2.IMREAD_COLOR)
        sh, sw = sf.shape[:2]
        # Zoom in tightly on the court & players, excluding bottom HUD bar from source image
        crop = sf[int(sh * 0.21) : int(sh * 0.945), int(sw * 0.09) : int(sw * 0.91)]
        target_w = (c1x1 - c1x0) - 24
        target_h = card_h - 68
        # Fit preserving aspect ratio cleanly inside card
        scale = min(target_w / crop.shape[1], target_h / crop.shape[0])
        nw, nh = int(round(crop.shape[1] * scale)), int(round(crop.shape[0] * scale))
        crop_rgb = cv2.cvtColor(cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        px = c1x0 + 12 + (target_w - nw) // 2
        py = cy0 + 50 + (target_h - nh) // 2
        img.paste(Image.fromarray(crop_rgb), (px, py))
        draw.rectangle([px - 1, py - 1, px + nw, py + nh], outline=(70, 148, 114), width=1)
        draw_centered_text(
            draw,
            (c1x0 + c1x1) / 2,
            cy1 - 24,
            "Hộp đỏ: player  •  Hộp xanh lá: feet  •  Chấm: điểm chiếu Homography",
            load_font(12, False),
            SUB_RGB,
        )
    elif panel_fallback and panel_fallback.exists():
        data = np.fromfile(str(panel_fallback), dtype=np.uint8)
        pf = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        img.paste(Image.fromarray(pf).resize((464, 330)), (c1x0 + 12, cy0 + 50))

    # --- Cards 2 & 3: Live D3-style half-court heatmaps ---
    sigma_m = float(tac_stats.get("smoothing_sigma_m", 0.11))
    player_names = sorted(df["player_name"].unique().tolist())
    hm_cards = [(534, 858, "2."), (876, 1200, "3.")]
    for idx, (cx0, cx1, prefix) in enumerate(hm_cards):
        draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=14, fill=CARD_BG_RGB, outline=CARD_BORDER_RGB, width=2)
        if idx < len(player_names):
            pname = player_names[idx]
            sub = df[df["player_name"] == pname]
            hdr = f"{prefix} {pname.upper()}  (n = {len(sub):,})"
            h_font = fit_font(draw, hdr, max_width=(cx1 - cx0) - 20, start_size=14, min_size=11, bold=True)
            draw_centered_text(draw, (cx0 + cx1) / 2, cy0 + 26, hdr, h_font, GOLD_RGB)
            hm_w = (cx1 - cx0) - 24
            hm_h = card_h - 68
            hm_img = _render_half_court_heatmap_pil(
                sub["x_norm_m"].to_numpy(),
                sub["y_norm_m"].to_numpy(),
                width=hm_w,
                height=hm_h,
                sigma_m=sigma_m,
                gamma=0.42,
            )
            img.paste(hm_img, (cx0 + 12, cy0 + 50))
            draw.rectangle([cx0 + 11, cy0 + 49, cx0 + 12 + hm_w, cy0 + 50 + hm_h], outline=(70, 148, 114), width=1)

    # Mini vertical colorbar on far right (x=1214..1250)
    cb_x0, cb_x1 = 1216, 1236
    cb_y0, cb_y1 = cy0 + 56, cy1 - 24
    cb_h = cb_y1 - cb_y0
    grad_idx = np.linspace(255, 0, cb_h).astype(np.uint8)
    cb_bgr = np.repeat(_HEAT_BGR_LUT[grad_idx][:, None, :], cb_x1 - cb_x0, axis=1)
    cb_rgb = cv2.cvtColor(cb_bgr, cv2.COLOR_BGR2RGB)
    img.paste(Image.fromarray(cb_rgb), (cb_x0, cb_y0))
    draw.rectangle([cb_x0 - 1, cb_y0 - 1, cb_x1, cb_y1], outline=SUB_RGB, width=1)
    draw.text((cb_x1 + 6, cb_y0), "1.0", font=load_font(12, True), fill=TEXT_RGB, anchor="lm")
    draw.text((cb_x1 + 6, (cb_y0 + cb_y1) / 2), "0.5", font=load_font(12, False), fill=SUB_RGB, anchor="lm")
    draw.text((cb_x1 + 6, cb_y1), "0.0", font=load_font(12, False), fill=SUB_RGB, anchor="lm")

    # --- 5 perfectly centered KPI cards ---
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
    bw, bh, gap = 228, 96, 21
    sx = (OUT_W - (5 * bw + 4 * gap)) // 2
    sy = 536
    for i, (k, v) in enumerate(kpis):
        x0 = sx + i * (bw + gap)
        cx = x0 + bw / 2
        draw.rounded_rectangle([x0, sy, x0 + bw, sy + bh], radius=12, fill=CARD_BG_RGB, outline=CARD_BORDER_RGB, width=2)
        k_font = fit_font(draw, k, max_width=bw - 18, start_size=14, min_size=11, bold=True)
        v_font = fit_font(draw, v, max_width=bw - 18, start_size=24, min_size=18, bold=True)
        draw_centered_text(draw, cx, sy + 28, k, k_font, GOLD_RGB)
        draw_centered_text(draw, cx, sy + 64, v, v_font, (255, 255, 255))

    draw_centered_text(
        draw,
        OUT_W // 2,
        674,
        "Trường ĐH Công nghệ Kỹ thuật TP.HCM  •  Cảm ơn thầy và các bạn đã theo dõi!",
        load_font(17, False),
        (206, 226, 218),
    )
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


class MinimapRenderer:
    """Fast real-time 2D BWF court minimap with live cumulative heatmap (D3 style + crisp PIL badges)."""

    def __init__(self, width: int = 368, height: int = 562) -> None:
        self.w = width
        self.h = height
        self.pad_x = 24
        self.pad_y = 22
        self.scale_x = (width - 2 * self.pad_x) / COURT_WIDTH_M
        self.scale_y = (height - 2 * self.pad_y) / COURT_LENGTH_M
        self.base_court = self._render_base_court()
        self.gh, self.gw = 268, 122  # 5 cm cells matching static heatmap
        self.accum = np.zeros((self.gh, self.gw), dtype=np.float32)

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
        cv2.line(im, self.m_to_px(-0.18, NET_Y_M), self.m_to_px(COURT_WIDTH_M + 0.18, NET_Y_M), (102, 209, 255), 3)
        return im

    def add_point(self, xm: float, ym: float) -> None:
        gx = int(round((xm / COURT_WIDTH_M) * (self.gw - 1)))
        gy = int(round((ym / COURT_LENGTH_M) * (self.gh - 1)))
        if 0 <= gx < self.gw and 0 <= gy < self.gh:
            self.accum[gy, gx] += 1.0

    def render(
        self,
        current_markers: list[tuple[float, float, tuple[int, int, int], str]],
        trails: dict[str, list[tuple[float, float]]],
    ) -> np.ndarray:
        canvas = self.base_court.copy()
        if self.accum.max() > 0:
            blurred = gaussian_filter(self.accum, sigma=2.2)  # 0.11m on 5cm cells
            mx = float(blurred.max())
            if mx > 0:
                norm = np.clip(blurred / mx, 0.0, 1.0) ** 0.42
                norm_u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
                heat_bgr = _HEAT_BGR_LUT[norm_u8]
                alpha_map = _HEAT_ALPHA_LUT[norm_u8]
                inner_w = int(round(COURT_WIDTH_M * self.scale_x))
                inner_h = int(round(COURT_LENGTH_M * self.scale_y))
                heat_r = cv2.resize(heat_bgr, (inner_w, inner_h), interpolation=cv2.INTER_LINEAR)
                alpha_r = cv2.resize(alpha_map, (inner_w, inner_h), interpolation=cv2.INTER_LINEAR)[:, :, None]
                y0, x0 = self.pad_y, self.pad_x
                roi = canvas[y0 : y0 + inner_h, x0 : x0 + inner_w].astype(np.float32)
                canvas[y0 : y0 + inner_h, x0 : x0 + inner_w] = (
                    heat_r.astype(np.float32) * alpha_r + roi * (1.0 - alpha_r)
                ).astype(np.uint8)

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
                col = KV_DOT_BGR if "Kunlavut" in name else SYQ_DOT_BGR
                for i in range(1, len(pts)):
                    p1 = self.m_to_px(pts[i - 1][0], pts[i - 1][1])
                    p2 = self.m_to_px(pts[i][0], pts[i][1])
                    cv2.line(canvas, p1, p2, col, 2, cv2.LINE_AA)

        # Draw player dots
        marker_pxs = []
        for xm, ym, col_bgr, tag in current_markers:
            pt = self.m_to_px(xm, ym)
            cv2.circle(canvas, pt, 8, col_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 10, (255, 255, 255), 2, cv2.LINE_AA)
            marker_pxs.append((pt[0], pt[1], tag))

        # Overlay crisp Pillow rounded pill badges for KV / SYQ (zero pixelated OpenCV text!)
        if marker_pxs:
            pil_mm = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_mm)
            badge_font = load_font(12, True)
            for px, py, tag in marker_pxs:
                bg = KV_BADGE_RGB if tag == "KV" else SYQ_BADGE_RGB
                bw = 32 if tag == "KV" else 40
                # Offset right normally; flip left if near right edge
                if px + 14 + bw <= self.w - 8:
                    bcx = px + 14 + bw / 2
                else:
                    bcx = px - 14 - bw / 2
                bcy = max(18, min(self.h - 18, py))
                draw_pill(draw, bcx, bcy, tag, badge_font, bg_rgb=bg, fg_rgb=(255, 255, 255), border_rgb=(255, 255, 255), pad_x=7, pad_y=3)
            canvas = cv2.cvtColor(np.array(pil_mm), cv2.COLOR_RGB2BGR)
        return canvas


def compose_split_frame(
    video_panel: np.ndarray,
    minimap_img: np.ndarray,
    mode_badge: str,
    match_time_sec: float,
    total_samples: int,
    swap_active: bool,
    is_fast_forward: bool = False,
) -> np.ndarray:
    """Compose a clean 1280x720 broadcast split-screen dashboard frame."""
    img = Image.new("RGB", (OUT_W, OUT_H), BG_RGB)
    draw = ImageDraw.Draw(img)

    # Left video panel: 832x468 at (28, 118)
    vw, vh = 832, 468
    vp_rgb = cv2.cvtColor(cv2.resize(video_panel, (vw, vh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    img.paste(Image.fromarray(vp_rgb), (28, 118))
    draw.rectangle([27, 117, 28 + vw, 118 + vh], outline=CARD_BORDER_RGB, width=2)

    # Right minimap panel: 368x562 at (884, 96)
    mm_x0, mm_w = 884, 368
    mm_cx = mm_x0 + mm_w / 2  # 1068
    mm_rgb = cv2.cvtColor(cv2.resize(minimap_img, (mm_w, 562), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    img.paste(Image.fromarray(mm_rgb), (mm_x0, 96))
    draw.rectangle([mm_x0 - 1, 95, mm_x0 + mm_w, 96 + 562], outline=CARD_BORDER_RGB, width=2)

    # Progress bar under video panel (0 -> 600s)
    prog = float(np.clip(match_time_sec / 600.0, 0.0, 1.0))
    bx0, by0, bx1, by1 = 28, 608, 28 + vw, 624
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(40, 68, 56), outline=(142, 188, 168), width=1)
    if prog > 0.01:
        fill_x1 = max(bx0 + 16, bx0 + int((bx1 - bx0) * prog))
        draw.rounded_rectangle([bx0, by0, fill_x1, by1], radius=8, fill=MINT_RGB)

    # Title
    draw.text((28, 22), "DEMO TRỰC TIẾP: PHÁT HIỆN BÀN CHÂN & HEATMAP 10 PHÚT", font=load_font(26, True), fill=(255, 255, 255))

    # Subtitle pills row (y=76)
    mode_bg = (196, 128, 26) if is_fast_forward else (36, 134, 96)
    next_x = draw_pill_left(draw, 28, 82, mode_badge, load_font(13, True), bg_rgb=mode_bg, fg_rgb=(255, 255, 255), pad_x=12, pad_y=5)
    match_txt = "Kunlavut (KV) vs Shi Yu Qi (SYQ)"
    draw.text((next_x + 14, 82), match_txt, font=load_font(17, False), fill=TEXT_RGB, anchor="lm")
    mb = draw.textbbox((0, 0), match_txt, font=load_font(17, False))
    set_x = next_x + 14 + (mb[2] - mb[0]) + 14
    set_txt = "Đã đổi sân Set 2" if swap_active else "Set 1"
    set_bg = (72, 108, 178) if swap_active else (40, 76, 62)
    draw_pill_left(draw, int(set_x), 82, set_txt, load_font(13, True), bg_rgb=set_bg, fg_rgb=GOLD_RGB if swap_active else MINT_RGB, border_rgb=CARD_BORDER_RGB, pad_x=11, pad_y=5)

    # Centered minimap header & footer (exact center x=1068)
    draw_centered_text(draw, mm_cx, 74, "SÂN 2D CHUẨN BWF (TÍCH LŨY)", load_font(16, True), SUB_RGB)
    draw_centered_text(draw, mm_cx, 678, "KV (đỏ)  •  SYQ (xanh lam)  •  Lưới (vàng)", load_font(14, False), (208, 228, 220))

    # Bottom clock & sample counter
    mm_s, ss_s = divmod(int(min(600, max(0, match_time_sec))), 60)
    draw.text(
        (28, 648),
        f"Thời gian trận đấu: {mm_s:02d}:{ss_s:02d} / 10:00    |    Điểm tọa độ tích lũy: {total_samples:,}",
        font=load_font(18, True),
        fill=TEXT_RGB,
        anchor="lm",
    )

    # Context-accurate legend (1x boxes vs 15x dots!)
    if is_fast_forward:
        legend_txt = "Chấm đỏ: bàn chân Kunlavut (KV)   •   Chấm xanh lam: bàn chân Shi Yu Qi (SYQ)   •   Tích lũy 5 FPS từ CSV"
    else:
        legend_txt = "Hộp đỏ: player   •   Hộp xanh lá: feet   •   Chấm xanh lá: điểm bàn chân chiếu qua Homography"
    draw.text((28, 678), legend_txt, font=load_font(14, False), fill=SUB_RGB, anchor="lm")

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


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
    parser.add_argument("--swap-time", type=float, default=454.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--sample-frame", default="", help="Optional path to sample_tracking_frame.jpg")
    parser.add_argument("--preview-dir", default="", help="Export 5 preview JPEGs and exit quickly (no full encode)")
    args = parser.parse_args()

    corners_px, H, H_inv, calib_data = load_calibration(args.calibration)
    hom_metrics = calib_data.get("reprojection_metrics", {})
    model_metrics = json.loads(Path(args.model_metrics).read_text(encoding="utf-8"))
    tac_stats = json.loads(Path(args.tactical_stats).read_text(encoding="utf-8"))
    df = pd.read_csv(args.csv).sort_values(["time_sec", "half"]).reset_index(drop=True)

    panel_path = Path(args.panel_img)
    sf_path = Path(args.sample_frame) if args.sample_frame else (panel_path.parent / "sample_tracking_frame.jpg")

    title_card = build_title_card()
    calib_card = build_calibration_card(Path(args.verify_img), hom_metrics)
    summary_card = build_summary_card(sf_path, df, model_metrics, tac_stats, panel_fallback=panel_path)

    if args.preview_dir:
        pdir = Path(args.preview_dir)
        pdir.mkdir(parents=True, exist_ok=True)

        def save_jpg(name: str, bgr: np.ndarray) -> None:
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if ok:
                (pdir / name).write_bytes(buf.tobytes())

        save_jpg("preview_1_title.jpg", title_card)
        save_jpg("preview_2_calib.jpg", calib_card)
        save_jpg("preview_5_outro.jpg", summary_card)

        # Render single representative 1x frame (t=23.0s) and 15x frame (t=302.0s)
        cap = cv2.VideoCapture(str(args.video))
        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        model = YOLO(str(args.weights))
        names = {int(k): str(v) for k, v in model.names.items()}
        p_ids = {k for k, v in names.items() if v.lower() == "player"} or {0}
        f_ids = {k for k, v in names.items() if v.lower() == "feet"} or {1}

        # 1x preview at t=23.0s
        mm1 = MinimapRenderer()
        trails1: dict[str, list[tuple[float, float]]] = {"Kunlavut Vitidsarn": [], "Shi Yu Qi": []}
        sub1 = df[df["time_sec"] <= 23.0]
        for r in sub1.itertuples(index=False):
            mm1.add_point(float(r.x_m), float(r.y_m))
            if float(r.time_sec) >= 19.0:
                tr = trails1[str(r.player_name)]
                if tr and np.hypot(float(r.x_m) - tr[-1][0], float(r.y_m) - tr[-1][1]) > 1.5:
                    tr.clear()
                tr.append((float(r.x_m), float(r.y_m)))
                if len(tr) > 12:
                    tr.pop(0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(23.0 * vid_fps)))
        ok, fr1 = cap.read()
        markers1 = []
        if ok and fr1 is not None:
            res = model.predict(fr1, imgsz=args.imgsz, conf=0.25, verbose=False)[0]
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
            far_b = near_b = None
            p_cands.sort(key=lambda t: t[1], reverse=True)
            for pb, _ in p_cands:
                fi, fb, _ = pair_feet_to_player(pb, f_cands, used)
                u, v = (0.5 * (fb[0] + fb[2]), fb[3]) if fb is not None and fi is not None else (0.5 * (pb[0] + pb[2]), pb[3] - 0.02 * (pb[3] - pb[1]))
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
            ov_line = draw_bwf_overlay(fr1, corners_px, H_inv=H_inv, line_color=(255, 255, 160), thickness=1, draw_labels=False)
            vis1 = cv2.addWeighted(ov_line, 0.28, fr1, 0.72, 0)
            for item in (x for x in (far_b, near_b) if x is not None):
                px1, py1, px2, py2 = [int(round(x)) for x in item["pb"]]
                cv2.rectangle(vis1, (px1, py1), (px2, py2), (0, 0, 255), 2)
                if item["fb"] is not None:
                    fx1, fy1, fx2, fy2 = [int(round(x)) for x in item["fb"]]
                    cv2.rectangle(vis1, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
                cv2.circle(vis1, (int(item["u"]), int(item["v"])), 5, (0, 255, 0), -1, cv2.LINE_AA)
                tag = "KV" if "Kunlavut" in item["name"] else "SYQ"
                markers1.append((item["x"], item["y"], KV_DOT_BGR if tag == "KV" else SYQ_DOT_BGR, tag))
            save_jpg("preview_3_1x.jpg", compose_split_frame(vis1, mm1.render(markers1, trails1), "PHÁT THỰC TẾ 1x", 23.0, len(sub1), False, is_fast_forward=False))

        # 15x preview at t=500.0s (shows Set 2 swap badge + dot legend + rich heatmap)
        mm2 = MinimapRenderer()
        trails2: dict[str, list[tuple[float, float]]] = {"Kunlavut Vitidsarn": [], "Shi Yu Qi": []}
        sub2 = df[df["time_sec"] <= 500.0]
        latest2: dict[str, tuple[float, float, float, float]] = {}
        for r in sub2.itertuples(index=False):
            xm, ym = float(r.x_m), float(r.y_m)
            mm2.add_point(xm, ym)
            pname = str(r.player_name)
            if float(r.time_sec) >= 496.0:
                tr = trails2[pname]
                if tr and np.hypot(xm - tr[-1][0], ym - tr[-1][1]) > 1.6:
                    tr.clear()
                tr.append((xm, ym))
                if len(tr) > 10:
                    tr.pop(0)
            latest2[pname] = (xm, ym, float(r.foot_u), float(r.foot_v))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(500.0 * vid_fps)))
        ok2, fr2 = cap.read()
        if ok2 and fr2 is not None:
            ov_l = draw_bwf_overlay(fr2, corners_px, H_inv=H_inv, line_color=(255, 255, 160), thickness=1, draw_labels=False)
            vis2 = cv2.addWeighted(ov_l, 0.24, fr2, 0.76, 0)
            markers2 = []
            for pname, (xm, ym, u, v) in latest2.items():
                tag = "KV" if "Kunlavut" in pname else "SYQ"
                col = KV_DOT_BGR if tag == "KV" else SYQ_DOT_BGR
                cv2.circle(vis2, (int(round(u)), int(round(v))), 7, col, -1, cv2.LINE_AA)
                cv2.circle(vis2, (int(round(u)), int(round(v))), 9, (255, 255, 255), 2, cv2.LINE_AA)
                markers2.append((xm, ym, col, tag))
            save_jpg("preview_4_15x.jpg", compose_split_frame(vis2, mm2.render(markers2, trails2), "TUA NHANH 15x", 500.0, len(sub2), True, is_fast_forward=True))
        cap.release()
        print(f"PREVIEW DONE -> {pdir}")
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    print("1/5 Writing title card (10s)...", flush=True)
    write_static_card(title_card, 10.0)

    print("2/5 Writing calibration card (12s)...", flush=True)
    write_static_card(calib_card, 12.0)

    # 3/5: 1x real-time split-screen demo (20s -> 600 frames)
    print("3/5 Rendering 20s real-time tracking segment (1x)...", flush=True)
    model = YOLO(str(args.weights))
    names = {int(k): str(v) for k, v in model.names.items()}
    p_ids = {k for k, v in names.items() if v.lower() == "player"} or {0}
    f_ids = {k for k, v in names.items() if v.lower() == "feet"} or {1}

    cap = cv2.VideoCapture(str(args.video))
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    minimap = MinimapRenderer()
    trails: dict[str, list[tuple[float, float]]] = {"Kunlavut Vitidsarn": [], "Shi Yu Qi": []}
    total_pts = 0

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
            far_b = near_b = None
            p_cands.sort(key=lambda t: t[1], reverse=True)
            for pb, _ in p_cands:
                fi, fb, _ = pair_feet_to_player(pb, f_cands, used)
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
            last_tracked = [x for x in (far_b, near_b) if x is not None]

        vis = frame.copy()
        ov_line = draw_bwf_overlay(vis, corners_px, H_inv=H_inv, line_color=(255, 255, 160), thickness=1, draw_labels=False)
        vis = cv2.addWeighted(ov_line, 0.28, vis, 0.72, 0)
        markers = []
        for item in last_tracked:
            px1, py1, px2, py2 = [int(round(x)) for x in item["pb"]]
            cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 0, 255), 2)
            if item["fb"] is not None:
                fx1, fy1, fx2, fy2 = [int(round(x)) for x in item["fb"]]
                cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
            cv2.circle(vis, (int(item["u"]), int(item["v"])), 5, (0, 255, 0), -1, cv2.LINE_AA)
            tag = "KV" if "Kunlavut" in item["name"] else "SYQ"
            col = KV_DOT_BGR if tag == "KV" else SYQ_DOT_BGR
            markers.append((item["x"], item["y"], col, tag))

        mm_img = minimap.render(markers, trails)
        dash = compose_split_frame(vis, mm_img, "PHÁT THỰC TẾ 1x", cur_t, total_pts, cur_t >= args.swap_time, is_fast_forward=False)
        write_frame(dash)

    # 4/5: 15x fast-forward accumulation from 0:35 -> 10:00 (38 seconds -> 1140 frames!)
    print("4/5 Rendering 38s fast-forward 10-minute accumulation (00:35 -> 10:00)...", flush=True)
    ff_start = 35.0
    ff_end = 600.0
    ff_seconds = 38.0
    ff_frames = int(round(ff_seconds * FPS))
    trails = {"Kunlavut Vitidsarn": [], "Shi Yu Qi": []}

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
            col = KV_DOT_BGR if tag == "KV" else SYQ_DOT_BGR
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
                vis = cv2.addWeighted(ov_l, 0.24, raw_f, 0.76, 0)
                for pname, (xm, ym, u, v, _) in latest_by_player.items():
                    col = KV_DOT_BGR if "Kunlavut" in pname else SYQ_DOT_BGR
                    cv2.circle(vis, (int(round(u)), int(round(v))), 7, col, -1, cv2.LINE_AA)
                    cv2.circle(vis, (int(round(u)), int(round(v))), 9, (255, 255, 255), 2, cv2.LINE_AA)
                last_vid_panel = vis

        mm_img = minimap.render(markers, trails)
        dash = compose_split_frame(last_vid_panel, mm_img, "TUA NHANH 15x", sim_t, total_pts, sim_t >= args.swap_time, is_fast_forward=True)
        write_frame(dash)
        if i % 300 == 0:
            print(f"  fast-forward frame {i}/{ff_frames} (sim_t={sim_t:.1f}s, pts={total_pts})", flush=True)

    cap.release()

    # 5/5: Final summary card (20s -> total 10+12+20+38+20 = 100s < 120s!)
    print("5/5 Writing final summary card (20s)...", flush=True)
    write_static_card(summary_card, 20.0)

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed (exit {ret}):\n{stderr[-1500:]}")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"DONE! Rendered demo video -> {out_path} ({size_mb:.2f} MB, 100.0s, 1280x720 H.264)")


if __name__ == "__main__":
    main()
