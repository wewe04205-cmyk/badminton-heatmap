"""Generate BWF-accurate 2D badminton activity heatmaps and tactical zone analytics from CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

from court_calibration import (
    CENTER_X_M,
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    DOUBLES_LONG_SERVICE_INSET_M,
    NET_Y_M,
    SHORT_SERVICE_FROM_NET_M,
    SINGLES_INSET_M,
)

# Classic matte BWF green court palette matching teacher's reference heatmap
COURT_BG_HEX = "#427e51"
OUTER_BG_HEX = "#397047"
LINE_COLOR = "#f4f7f5"

# Ocean blue -> turquoise -> lime/olive green -> yellow-olive -> burnt orange -> rust red
# Crisp transparent-to-blue contour edge eliminates muddy haze on empty green court
HEATMAP_COLORS = [
    (0.00, (0.11, 0.42, 0.59, 0.00)),
    (0.10, (0.11, 0.42, 0.59, 0.00)),
    (0.14, (0.11, 0.42, 0.59, 0.85)),
    (0.38, (0.13, 0.69, 0.60, 0.88)),
    (0.54, (0.45, 0.76, 0.34, 0.90)),
    (0.72, (0.69, 0.73, 0.17, 0.91)),
    (0.89, (0.76, 0.41, 0.12, 0.93)),
    (1.00, (0.60, 0.16, 0.10, 0.95)),
]
BADMINTON_CMAP = LinearSegmentedColormap.from_list("badminton_heat", HEATMAP_COLORS, N=256)
DEFAULT_SIGMA_M = 0.11
DEFAULT_GAMMA = 0.42


def draw_bwf_court_ax(ax, half_only: bool = False, show_labels: bool = True, line_lw: float = 2.0) -> None:
    """Draw an official BWF court on a Matplotlib axis (units: meters).

    When `half_only=True`, draws the canonical near half-court (Y from 6.70m net to 13.40m baseline).
    We display Y top-to-bottom so the NET is at the top and BASELINE is at the bottom (matching camera perspective).
    """
    ax.set_facecolor(OUTER_BG_HEX)
    y_min = NET_Y_M if half_only else 0.0
    y_max = COURT_LENGTH_M

    # Green inner playing mat
    rect = plt.Rectangle((0.0, y_min), COURT_WIDTH_M, y_max - y_min, facecolor=COURT_BG_HEX, edgecolor="none", zorder=1)
    ax.add_patch(rect)

    # Outer boundary lines
    ax.plot([0, COURT_WIDTH_M, COURT_WIDTH_M, 0, 0], [y_min, y_min, y_max, y_max, y_min], color=LINE_COLOR, lw=line_lw, alpha=0.92, zorder=4)
    # Singles sidelines
    for sx in (SINGLES_INSET_M, COURT_WIDTH_M - SINGLES_INSET_M):
        ax.plot([sx, sx], [y_min, y_max], color=LINE_COLOR, lw=line_lw * 0.9, alpha=0.92, zorder=4)

    # Short service lines, doubles long service lines, center lines
    if half_only:
        ss_near = NET_Y_M + SHORT_SERVICE_FROM_NET_M
        dl_near = COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M
        ax.plot([0, COURT_WIDTH_M], [ss_near, ss_near], color=LINE_COLOR, lw=line_lw * 0.9, alpha=0.92, zorder=4)
        ax.plot([0, COURT_WIDTH_M], [dl_near, dl_near], color=LINE_COLOR, lw=line_lw * 0.9, alpha=0.92, zorder=4)
        ax.plot([CENTER_X_M, CENTER_X_M], [ss_near, COURT_LENGTH_M], color=LINE_COLOR, lw=line_lw * 0.9, alpha=0.92, zorder=4)
        # Clean subtle net edge matching reference style
        ax.plot([-0.08, COURT_WIDTH_M + 0.08], [NET_Y_M, NET_Y_M], color="#e8f1eb", lw=line_lw * 1.15, alpha=0.95, zorder=5)
    else:
        for sy in (
            NET_Y_M - SHORT_SERVICE_FROM_NET_M,
            NET_Y_M + SHORT_SERVICE_FROM_NET_M,
            DOUBLES_LONG_SERVICE_INSET_M,
            COURT_LENGTH_M - DOUBLES_LONG_SERVICE_INSET_M,
        ):
            ax.plot([0, COURT_WIDTH_M], [sy, sy], color=LINE_COLOR, lw=line_lw * 0.9, alpha=0.92, zorder=4)
        ax.plot([CENTER_X_M, CENTER_X_M], [0.0, NET_Y_M - SHORT_SERVICE_FROM_NET_M], color=LINE_COLOR, lw=line_lw * 0.9, alpha=0.92, zorder=4)
        ax.plot([CENTER_X_M, CENTER_X_M], [NET_Y_M + SHORT_SERVICE_FROM_NET_M, COURT_LENGTH_M], color=LINE_COLOR, lw=line_lw * 0.9, alpha=0.92, zorder=4)
        # Net highlight
        ax.plot([-0.15, COURT_WIDTH_M + 0.15], [NET_Y_M, NET_Y_M], color="#ffd166", lw=line_lw * 1.4, ls="-", zorder=5)

    pad_x = 0.28
    pad_y = 0.25 if half_only else 0.35
    ax.set_xlim(-pad_x, COURT_WIDTH_M + pad_x)
    ax.set_ylim(y_max + pad_y, y_min - pad_y)  # Inverted Y: net at top for half-court, far baseline at top for full court
    ax.set_aspect("equal")

    if show_labels:
        ax.set_xlabel("Chiều rộng sân X (m)", fontsize=10, color="#1b262c")
        ax.set_ylabel("Chiều dài sân Y (m)", fontsize=10, color="#1b262c")
        ax.set_xticks([0.0, 0.46, 3.05, 5.64, 6.10])
        ax.set_xticklabels(["0", "0.46", "3.05", "5.64", "6.1"], fontsize=8)
        if half_only:
            ax.set_yticks([6.70, 8.68, 12.64, 13.40])
            ax.set_yticklabels(["Lưới\n(6.70)", "8.68", "12.64", "13.40"], fontsize=8)
        else:
            ax.set_yticks([0.0, 4.72, 6.70, 8.68, 13.40])
            ax.set_yticklabels(["0.0", "4.72", "6.70 (Lưới)", "8.68", "13.4"], fontsize=8)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def compute_density_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    y_min: float,
    y_max: float,
    bins_x: int = 220,
    bins_y: int = 240,
    sigma_m: float = DEFAULT_SIGMA_M,
    gamma: float = DEFAULT_GAMMA,
) -> tuple[np.ndarray, list[float]]:
    """Compute a crisp 2D Gaussian density grid with power-law dynamic-range compression.

    In singles badminton, base-position density is ~40-50x higher than corners/net wings.
    Applying (D / D_max)^gamma (gamma=0.42) reveals full-court footwork islands while
    keeping the central stance peaks distinct.
    """
    x_min_g, x_max_g = -0.30, COURT_WIDTH_M + 0.30
    y_min_g, y_max_g = y_min - 0.25, y_max + 0.25
    H, _, _ = np.histogram2d(xs, ys, bins=[bins_x, bins_y], range=[[x_min_g, x_max_g], [y_min_g, y_max_g]])
    dx = (x_max_g - x_min_g) / bins_x
    dy = (y_max_g - y_min_g) / bins_y
    grid = gaussian_filter(H.T, sigma=(sigma_m / dy, sigma_m / dx))
    max_val = float(grid.max())
    if max_val > 0:
        grid = np.clip(grid / max_val, 0.0, 1.0) ** gamma
    extent = [x_min_g, x_max_g, y_max_g, y_min_g]  # Matches inverted Y axis
    return grid, extent


def plot_single_heatmap(
    xs: np.ndarray,
    ys: np.ndarray,
    title: str,
    subtitle: str,
    out_path: Path,
    half_only: bool = True,
    sigma_m: float = DEFAULT_SIGMA_M,
    gamma: float = DEFAULT_GAMMA,
) -> None:
    """Save a polished BWF 2D heatmap figure."""
    y_min = NET_Y_M if half_only else 0.0
    y_max = COURT_LENGTH_M
    bins_y = 240 if half_only else 400
    grid, extent = compute_density_grid(xs, ys, y_min, y_max, bins_x=220, bins_y=bins_y, sigma_m=sigma_m, gamma=gamma)

    fig, ax = plt.subplots(figsize=(6.4, 6.2 if half_only else 8.8), dpi=180)
    fig.patch.set_facecolor("white")
    draw_bwf_court_ax(ax, half_only=half_only, show_labels=True, line_lw=2.1)
    im = ax.imshow(grid, extent=extent, cmap=BADMINTON_CMAP, vmin=0.0, vmax=1.0, interpolation="bilinear", origin="upper", zorder=3)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Mật độ hoạt động tương đối", fontsize=9)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

    ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold", pad=12, color="#122620")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def compute_player_stats(df_p: pd.DataFrame, player_name: str) -> dict:
    """Compute tactical zone percentages (normalized half-court) and movement metrics."""
    xs = df_p["x_norm_m"].to_numpy()
    ys = df_p["y_norm_m"].to_numpy()  # 6.70 (net) -> 13.40 (baseline)
    n = max(1, len(df_p))

    # Longitudinal depth zones (from net = 6.70m to baseline = 13.40m)
    front_pct = 100.0 * float((ys < 8.68).sum()) / n        # Short service zone (0 - 1.98m from net)
    mid_pct = 100.0 * float(((ys >= 8.68) & (ys < 11.40)).sum()) / n  # Base / midcourt zone
    back_pct = 100.0 * float((ys >= 11.40).sum()) / n       # Rear court / defense & smash zone

    # Lateral zones (within singles court 0.46 -> 5.64m; center band = 2.20..3.90m)
    left_pct = 100.0 * float((xs < 2.20).sum()) / n
    center_pct = 100.0 * float(((xs >= 2.20) & (xs <= 3.90)).sum()) / n
    right_pct = 100.0 * float((xs > 3.90).sum()) / n

    # Peak/mean "base position" relative to net and centerline
    mean_x = float(np.mean(xs))
    mean_y = float(np.mean(ys))
    dist_from_net = float(mean_y - NET_Y_M)
    dist_m = float(df_p.loc[~df_p["is_cut"], "step_m"].sum())
    # Estimate total continuous seconds represented (excluding cuts)
    valid_dt_sec = float((~df_p["is_cut"]).sum() * 0.2)  # ~5 FPS sampling
    avg_speed_mps = dist_m / max(1.0, valid_dt_sec)

    return {
        "player_name": player_name,
        "samples": int(len(df_p)),
        "direct_feet_pct": round(100.0 * float((df_p["source"] == "feet").mean()), 2),
        "mean_position_m": {"x_norm": round(mean_x, 2), "y_norm": round(mean_y, 2), "dist_from_net_m": round(dist_from_net, 2)},
        "depth_zones_pct": {
            "front_net": round(front_pct, 1),
            "mid_base": round(mid_pct, 1),
            "back_rear": round(back_pct, 1),
        },
        "lateral_zones_pct": {
            "left": round(left_pct, 1),
            "center": round(center_pct, 1),
            "right": round(right_pct, 1),
        },
        "filtered_distance_m": round(dist_m, 1),
        "avg_active_speed_mps": round(avg_speed_mps, 2),
        "cut_jumps_ignored": int(df_p["is_cut"].sum()),
    }


def plot_tactical_chart(stats_list: list[dict], out_path: Path) -> None:
    """Create a clean dual-panel bar chart comparing longitudinal and lateral court coverage."""
    names = [s["player_name"] for s in stats_list]
    colors = ["#e63946", "#2a9d8f"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel 1: Depth zones
    depth_labels = ["Trên lưới\n(<1.98m)", "Giữa sân\n(1.98–4.70m)", "Cuối sân\n(>4.70m)"]
    x = np.arange(len(depth_labels))
    w = 0.34
    for i, s in enumerate(stats_list):
        vals = [s["depth_zones_pct"]["front_net"], s["depth_zones_pct"]["mid_base"], s["depth_zones_pct"]["back_rear"]]
        bars = axes[0].bar(x + (i - 0.5) * w, vals, width=w, color=colors[i % 2], label=s["player_name"], edgecolor="white")
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(depth_labels, fontsize=9)
    axes[0].set_ylabel("Tỷ lệ thời gian (%)", fontsize=10)
    axes[0].set_title("Phân bố theo chiều dọc sân (10 phút)", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0, max(75, max(s["depth_zones_pct"]["mid_base"] for s in stats_list) + 15))
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5, loc="upper right")

    # Panel 2: Lateral zones
    lat_labels = ["Cánh trái\n(<2.20m)", "Trung tâm\n(2.20–3.90m)", "Cánh phải\n(>3.90m)"]
    x2 = np.arange(len(lat_labels))
    for i, s in enumerate(stats_list):
        vals = [s["lateral_zones_pct"]["left"], s["lateral_zones_pct"]["center"], s["lateral_zones_pct"]["right"]]
        bars = axes[1].bar(x2 + (i - 0.5) * w, vals, width=w, color=colors[i % 2], label=s["player_name"], edgecolor="white")
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(lat_labels, fontsize=9)
    axes[1].set_ylabel("Tỷ lệ thời gian (%)", fontsize=10)
    axes[1].set_title("Phân bố theo chiều ngang sân (10 phút)", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, max(75, max(s["lateral_zones_pct"]["center"] for s in stats_list) + 15))
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Thống kê vùng hoạt động chiến thuật (Kunlavut vs Shi Yu Qi — 10 phút)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_panel(
    sample_frame_path: Path | None,
    df: pd.DataFrame,
    player_names: list[str],
    out_path: Path,
    sigma_m: float = DEFAULT_SIGMA_M,
    gamma: float = DEFAULT_GAMMA,
) -> None:
    """Create a 3-panel hero figure: [Tracking Frame] -> [Player 1 Heatmap] | [Player 2 Heatmap]."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel 1: Tracking sample frame
    if sample_frame_path and sample_frame_path.exists():
        data = np.fromfile(str(sample_frame_path), dtype=np.uint8)
        im_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        axes[0].imshow(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB))
        axes[0].set_title("1. Phát hiện VĐV & bàn chân (YOLOv8n)", fontsize=11, fontweight="bold", pad=8)
    else:
        axes[0].text(0.5, 0.5, "Tracking Frame", ha="center", va="center")
    axes[0].axis("off")

    # Panels 2 & 3: Player 1 & Player 2 normalized 10-min heatmaps
    for idx, pname in enumerate(player_names[:2]):
        ax = axes[idx + 1]
        sub = df[df["player_name"] == pname]
        draw_bwf_court_ax(ax, half_only=True, show_labels=False, line_lw=2.0)
        grid, extent = compute_density_grid(
            sub["x_norm_m"].to_numpy(),
            sub["y_norm_m"].to_numpy(),
            NET_Y_M,
            COURT_LENGTH_M,
            bins_x=220,
            bins_y=240,
            sigma_m=sigma_m,
            gamma=gamma,
        )
        im = ax.imshow(grid, extent=extent, cmap=BADMINTON_CMAP, vmin=0.0, vmax=1.0, interpolation="bilinear", origin="upper", zorder=3)
        ax.set_title(f"{idx + 2}. Heatmap 10p — {pname}\n(n = {len(sub):,} điểm tọa độ)", fontsize=10.5, fontweight="bold", pad=8)

    fig.subplots_adjust(wspace=0.12)
    cbar_ax = fig.add_axes([0.925, 0.17, 0.015, 0.66])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Mật độ hoạt động", fontsize=9)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def slugify_name(name: str) -> str:
    return name.lower().replace(" ", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BWF badminton heatmaps and tactical charts.")
    parser.add_argument("--csv", required=True, help="Input positions_10min.csv path")
    parser.add_argument("--output-dir", required=True, help="Output directory for PNG charts & JSON stats")
    parser.add_argument("--sample-frame", default=None, help="Sample annotated tracking frame for comparison panel")
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA_M, help="Gaussian smoothing sigma in meters")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA, help="Power-law density compression exponent")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    if df.empty:
        raise ValueError(f"CSV has no rows: {args.csv}")

    # Full-court heatmap (raw camera-perspective coordinates across 10 min)
    plot_single_heatmap(
        df["x_m"].to_numpy(),
        df["y_m"].to_numpy(),
        title="Heatmap toàn sân cầu lông (10 phút thi đấu)",
        subtitle=f"Kunlavut Vitidsarn vs Shi Yu Qi  |  Tổng: {len(df):,} điểm tọa độ bàn chân",
        out_path=out_dir / "heatmap_full_court.png",
        half_only=False,
        sigma_m=args.sigma,
        gamma=args.gamma,
    )

    player_names = sorted(df["player_name"].unique().tolist())
    stats_list: list[dict] = []
    for pname in player_names:
        sub = df[df["player_name"] == pname]
        p_stats = compute_player_stats(sub, pname)
        stats_list.append(p_stats)
        fname = f"heatmap_{slugify_name(pname)}_10min.png"
        plot_single_heatmap(
            sub["x_norm_m"].to_numpy(),
            sub["y_norm_m"].to_numpy(),
            title=f"Heatmap 10 phút — {pname}",
            subtitle=f"Chuẩn hóa nửa sân (Lưới phía trên)  |  n = {len(sub):,} điểm  |  Chân trực tiếp: {p_stats['direct_feet_pct']:.1f}%",
            out_path=out_dir / fname,
            half_only=True,
            sigma_m=args.sigma,
            gamma=args.gamma,
        )

    plot_tactical_chart(stats_list, out_dir / "tactical_zones_chart.png")
    sample_p = Path(args.sample_frame) if args.sample_frame else None
    plot_comparison_panel(sample_p, df, player_names, out_dir / "heatmap_comparison_panel.png", sigma_m=args.sigma, gamma=args.gamma)

    stats_payload = {
        "total_samples": int(len(df)),
        "time_range_sec": [round(float(df["time_sec"].min()), 2), round(float(df["time_sec"].max()), 2)],
        "direct_feet_pct_overall": round(100.0 * float((df["source"] == "feet").mean()), 2),
        "smoothing_sigma_m": args.sigma,
        "density_scaling": f"power-law gamma={args.gamma:.2f} (max-normalized, contour cutoff=0.10-0.14)",
        "players": stats_list,
    }
    (out_dir / "tactical_stats.json").write_text(json.dumps(stats_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== TACTICAL ANALYTICS SUMMARY ===")
    print(json.dumps(stats_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
