"""Calibrate all training clips (and optional test clip) and export a 2x2 visual verification grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from court_calibration import (
    auto_detect_court_corners,
    compute_median_background,
    draw_bwf_overlay,
    evaluate_reprojection_error,
    save_calibration,
    write_image_safe,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-calibrate multiple fixed-camera badminton clips.")
    parser.add_argument("--videos-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--grid-out", required=True)
    args = parser.parse_args()

    vdir = Path(args.videos_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    names = ["train_japan", "train_korea", "train_china", "train_hylo_blue"]
    tiles = []
    results = {}

    for name in names:
        vp = vdir / f"{name}.mp4"
        if not vp.exists():
            print(f"SKIP missing: {vp}")
            continue
        bg = compute_median_background(vp, num_samples=25, max_sec=180.0)
        corners = auto_detect_court_corners(bg)
        metrics = evaluate_reprojection_error(bg, corners, search_radius=12)
        out_json = odir / f"court_corners_{name}.json"
        save_calibration(out_json, corners, bg.shape[:2], video_name=vp.name, metrics=metrics)
        ov = draw_bwf_overlay(bg, corners, thickness=2, draw_labels=True)
        txt = f"{name}: err={metrics['mean_error_px']:.2f}px ({metrics['mean_error_cm']:.1f}cm)"
        cv2.putText(ov, txt, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(ov, txt, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(ov, (640, 360), interpolation=cv2.INTER_AREA))
        results[name] = {
            "corners_px": corners.round(2).tolist(),
            "mean_error_px": metrics["mean_error_px"],
            "mean_error_cm": metrics["mean_error_cm"],
            "max_error_cm": metrics["max_error_cm"],
        }
        print(f"[{name}] corners={corners.round(1).tolist()} | err={metrics['mean_error_px']:.2f}px ({metrics['mean_error_cm']:.1f}cm)")

    if tiles:
        while len(tiles) < 4:
            tiles.append(np.zeros((360, 640, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
        write_image_safe(args.grid_out, grid, quality=92)
        print(f"Saved calibration grid -> {args.grid_out}")

    (odir / "court_corners_train_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
