"""Run the custom-trained 2-class YOLOv8 model (`player` + `feet`) on a full 10-minute video,
project foot ground-contact coordinates via Homography to real BWF court meters (6.10m x 13.40m),
handle Game 1 -> Game 2 side swaps, detect rally jump-cuts, and export positions CSV.

ZERO pose-estimation libraries used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from court_calibration import (
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    NET_Y_M,
    draw_bwf_overlay,
    load_calibration,
    project_points,
    write_image_safe,
)


def pair_feet_to_player(
    player_box: tuple[float, float, float, float],
    feet_boxes: list[tuple[tuple[float, float, float, float], float]],
    used_indices: set[int],
) -> tuple[int | None, tuple[float, float, float, float] | None, float]:
    """Match the best unused `feet` detection to a `player` box."""
    px1, py1, px2, py2 = player_box
    pw = max(1.0, px2 - px1)
    ph = max(1.0, py2 - py1)
    p_cx = 0.5 * (px1 + px2)
    p_bot = py2

    best_idx: int | None = None
    best_score = -1.0
    for idx, (fbox, fconf) in enumerate(feet_boxes):
        if idx in used_indices:
            continue
        fx1, fy1, fx2, fy2 = fbox
        f_cx = 0.5 * (fx1 + fx2)
        f_cy = 0.5 * (fy1 + fy2)
        # Foot box center must lie within horizontally padded player box and bottom ~45% vertically
        if not (px1 - 0.15 * pw <= f_cx <= px2 + 0.15 * pw):
            continue
        if not (py1 + 0.55 * ph <= f_cy <= py2 + 0.18 * ph):
            continue
        # Score combines confidence and alignment to player's bottom-center
        dx = abs(f_cx - p_cx) / pw
        dy = abs(fy2 - p_bot) / ph
        score = fconf - 0.35 * dx - 0.45 * dy
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx is None:
        return None, None, 0.0
    fbox, fconf = feet_boxes[best_idx]
    return best_idx, fbox, fconf


def draw_tracking_frame(
    frame: np.ndarray,
    tracked_players: list[dict],
    corners_px: np.ndarray | None = None,
    H_inv: np.ndarray | None = None,
    timestamp_sec: float = 0.0,
) -> np.ndarray:
    """Render clean tracking overlay matching the assignment's `heatmap.jpg` style."""
    vis = frame.copy()
    if corners_px is not None and H_inv is not None:
        # Subtle semi-transparent court boundary outline
        overlay = draw_bwf_overlay(vis, corners_px, H_inv=H_inv, line_color=(255, 255, 160), thickness=1, draw_labels=False)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    for tp in tracked_players:
        px1, py1, px2, py2 = [int(round(v)) for v in tp["player_box"]]
        cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 0, 255), 2)
        if tp["feet_box"] is not None:
            fx1, fy1, fx2, fy2 = [int(round(v)) for v in tp["feet_box"]]
            cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
            dot_color = (0, 255, 0)
        else:
            dot_color = (0, 200, 255)
        u, v = int(round(tp["foot_u"])), int(round(tp["foot_v"]))
        cv2.circle(vis, (u, v), 5, dot_color, -1, cv2.LINE_AA)
        cv2.circle(vis, (u, v), 7, (255, 255, 255), 1, cv2.LINE_AA)

        label = f"{tp['player_name']} ({tp['x_m']:.2f}m, {tp['y_m']:.2f}m)"
        ty = max(20, py1 - 8)
        cv2.putText(vis, label, (max(4, px1 - 10), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (max(4, px1 - 10), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    mm, ss = divmod(int(round(timestamp_sec)), 60)
    badge = f"t = {mm:02d}:{ss:02d}  |  Custom YOLOv8n (player + feet)"
    cv2.putText(vis, badge, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(vis, badge, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    return vis


def run_tracking(
    video_path: Path,
    weights_path: Path,
    calib_json: Path,
    output_csv: Path,
    sample_frame_out: Path | None = None,
    summary_json: Path | None = None,
    start_sec: float = 0.0,
    duration_sec: float = 600.0,
    sample_fps: float = 5.0,
    imgsz: int = 416,
    conf_player: float = 0.35,
    conf_feet: float = 0.25,
    player_near_game1: str = "Kunlavut Vitidsarn",
    player_far_game1: str = "Shi Yu Qi",
    swap_times_sec: list[float] | None = None,
    cut_jump_m: float = 1.50,
    sample_snapshot_sec: float = 35.0,
) -> pd.DataFrame:
    """Process a fixed-camera singles match segment and save real-world foot coordinates CSV."""
    corners_px, H, H_inv, _ = load_calibration(calib_json)
    model = YOLO(str(weights_path))
    names = {int(k): str(v) for k, v in model.names.items()}
    player_cls_ids = {k for k, v in names.items() if v.lower() == "player"} or {0}
    feet_cls_ids = {k for k, v in names.items() if v.lower() == "feet"} or {1}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_sec = min(total_frames / vid_fps, start_sec + duration_sec)
    stride = max(1, int(round(vid_fps / sample_fps)))
    start_frame = max(0, int(round(start_sec * vid_fps)))
    end_frame = min(total_frames, int(round(end_sec * vid_fps)))
    swaps = sorted(swap_times_sec or [])

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    print(
        f"Tracking {video_path.name}: {start_sec:.1f}s -> {end_sec:.1f}s "
        f"(~{(end_frame - start_frame) // stride} sampled frames @ ~{vid_fps / stride:.2f} FPS), "
        f"swap_times={swaps}"
    )

    rows: list[dict] = []
    last_pos: dict[str, tuple[float, float, float]] = {}  # player -> (t, x_norm, y_norm)
    saved_sample = False
    best_snapshot_score = -1.0
    best_snapshot_img = None

    processed = 0
    local_idx = 0
    frame_idx = start_frame
    min_conf = min(conf_player, conf_feet)

    while frame_idx < end_frame:
        if not cap.grab():
            break
        if local_idx % stride == 0:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                local_idx += 1
                frame_idx += 1
                continue

            fh, fw = frame.shape[:2]
            t_sec = frame_idx / vid_fps
            # Number of side swaps completed by time t_sec
            num_swaps = sum(1 for st in swaps if t_sec >= st)
            far_name = player_far_game1 if (num_swaps % 2 == 0) else player_near_game1
            near_name = player_near_game1 if (num_swaps % 2 == 0) else player_far_game1

            res = model.predict(frame, imgsz=imgsz, conf=min_conf, verbose=False)[0]
            player_cands: list[tuple[tuple[float, float, float, float], float]] = []
            feet_cands: list[tuple[tuple[float, float, float, float], float]] = []

            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    cid = int(b.cls[0].cpu().numpy())
                    conf = float(b.conf[0].cpu().numpy())
                    xyxy = tuple(float(v) for v in b.xyxy[0].cpu().numpy())
                    if cid in player_cls_ids and conf >= conf_player:
                        bh = xyxy[3] - xyxy[1]
                        if fh * 0.08 <= bh <= fh * 0.62:
                            player_cands.append((xyxy, conf))
                    elif cid in feet_cls_ids and conf >= conf_feet:
                        feet_cands.append((xyxy, conf))

            # Pair feet & project to court coordinates, keep best far-half and best near-half player
            used_feet: set[int] = set()
            far_best = None
            near_best = None

            player_cands.sort(key=lambda t: t[1], reverse=True)
            for pbox, pconf in player_cands:
                f_idx, fbox, fconf = pair_feet_to_player(pbox, feet_cands, used_feet)
                if fbox is not None and f_idx is not None:
                    u_foot = 0.5 * (fbox[0] + fbox[2])
                    v_foot = fbox[3]
                    source = "feet"
                else:
                    # Fallback when far player's feet are occluded behind the net
                    u_foot = 0.5 * (pbox[0] + pbox[2])
                    v_foot = pbox[3] - 0.02 * (pbox[3] - pbox[1])
                    source = "fallback"

                xm, ym = project_points(np.array([[u_foot, v_foot]], dtype=np.float32), H)[0]
                xm, ym = float(xm), float(ym)
                # Filter umpires, line judges, spectators outside playable court margin
                if not (-0.80 <= xm <= COURT_WIDTH_M + 0.80 and -0.80 <= ym <= COURT_LENGTH_M + 0.80):
                    continue

                if f_idx is not None:
                    used_feet.add(f_idx)

                entry = {
                    "player_box": pbox,
                    "player_conf": pconf,
                    "feet_box": fbox,
                    "feet_conf": fconf,
                    "foot_u": u_foot,
                    "foot_v": v_foot,
                    "x_m": xm,
                    "y_m": ym,
                    "source": source,
                }
                if ym < NET_Y_M:
                    if far_best is None:
                        entry["half"] = "far"
                        entry["player_name"] = far_name
                        far_best = entry
                else:
                    if near_best is None:
                        entry["half"] = "near"
                        entry["player_name"] = near_name
                        near_best = entry

                if far_best is not None and near_best is not None:
                    break

            tracked_now = [e for e in (far_best, near_best) if e is not None]
            for e in tracked_now:
                # Normalize both halves to the canonical near half-court (6.10m x 6.70m, net at y=6.70)
                # so each player's full 10-minute heatmap aggregates consistently even after side swaps!
                if e["half"] == "near":
                    x_norm = e["x_m"]
                    y_norm = e["y_m"]  # [6.70, 13.40]
                else:
                    # 180-degree court rotation maps far-left/right cleanly to near perspective
                    x_norm = COURT_WIDTH_M - e["x_m"]
                    y_norm = COURT_LENGTH_M - e["y_m"]  # [6.70, 13.40]

                pname = e["player_name"]
                step_m = 0.0
                is_cut = False
                if pname in last_pos:
                    prev_t, prev_x, prev_y = last_pos[pname]
                    dt = t_sec - prev_t
                    dist = float(np.hypot(x_norm - prev_x, y_norm - prev_y))
                    if dt > 0.75 or dist > cut_jump_m:
                        is_cut = True
                    else:
                        step_m = dist
                last_pos[pname] = (t_sec, x_norm, y_norm)

                rows.append(
                    {
                        "frame_idx": frame_idx,
                        "time_sec": round(t_sec, 3),
                        "half": e["half"],
                        "player_name": pname,
                        "source": e["source"],
                        "player_conf": round(e["player_conf"], 4),
                        "feet_conf": round(e["feet_conf"], 4),
                        "foot_u": round(e["foot_u"], 2),
                        "foot_v": round(e["foot_v"], 2),
                        "x_m": round(e["x_m"], 4),
                        "y_m": round(e["y_m"], 4),
                        "x_norm_m": round(x_norm, 4),
                        "y_norm_m": round(y_norm, 4),
                        "step_m": round(step_m, 4),
                        "is_cut": bool(is_cut),
                        "game_swap_count": num_swaps,
                    }
                )

            # Capture a clean representative tracking frame (both players detected with direct feet boxes)
            if sample_frame_out is not None and len(tracked_now) == 2:
                both_feet = sum(1 for e in tracked_now if e["source"] == "feet")
                closeness = -abs(t_sec - sample_snapshot_sec) / 60.0
                snap_score = both_feet * 10.0 + sum(e["player_conf"] + e["feet_conf"] for e in tracked_now) + closeness
                if both_feet == 2 and (not saved_sample or snap_score > best_snapshot_score) and (start_sec + 5 <= t_sec <= start_sec + 180):
                    best_snapshot_score = snap_score
                    best_snapshot_img = draw_tracking_frame(frame, tracked_now, corners_px=corners_px, H_inv=H_inv, timestamp_sec=t_sec)
                    saved_sample = True

            processed += 1
            if processed % 400 == 0:
                print(f"  processed {processed} frames (t={t_sec:.1f}s), total detections={len(rows)}")

        local_idx += 1
        frame_idx += 1

    cap.release()

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")

    if sample_frame_out is not None and best_snapshot_img is not None:
        write_image_safe(sample_frame_out, best_snapshot_img, quality=95)
        print(f"Saved sample tracking frame -> {sample_frame_out}")

    total_rows = len(df)
    direct_feet_rows = int((df["source"] == "feet").sum()) if total_rows else 0
    fallback_rows = total_rows - direct_feet_rows
    summary = {
        "video": video_path.name,
        "start_sec": start_sec,
        "end_sec": round(end_sec, 2),
        "duration_min": round((end_sec - start_sec) / 60.0, 2),
        "sampled_frames": processed,
        "effective_sample_fps": round(processed / max(1e-6, end_sec - start_sec), 2),
        "total_detections": total_rows,
        "direct_feet_detections": direct_feet_rows,
        "direct_feet_pct": round(100.0 * direct_feet_rows / max(1, total_rows), 2),
        "fallback_detections": fallback_rows,
        "swap_times_sec": swaps,
        "players": {},
    }
    if total_rows:
        for pname, g in df.groupby("player_name"):
            summary["players"][str(pname)] = {
                "samples": int(len(g)),
                "direct_feet_pct": round(100.0 * float((g["source"] == "feet").mean()), 2),
                "distance_m_filtered": round(float(g.loc[~g["is_cut"], "step_m"].sum()), 1),
                "cut_jumps_ignored": int(g["is_cut"].sum()),
            }

    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== TRACKING SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run custom YOLOv8 player+feet tracking over 10-minute video.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--sample-frame", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=600.0)
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--conf-player", type=float, default=0.35)
    parser.add_argument("--conf-feet", type=float, default=0.25)
    parser.add_argument("--player-near", default="Kunlavut Vitidsarn")
    parser.add_argument("--player-far", default="Shi Yu Qi")
    parser.add_argument("--swap-times", default="", help="Comma-separated side-swap timestamps in seconds (e.g. 462)")
    args = parser.parse_args()

    swaps = [float(x.strip()) for x in args.swap_times.split(",") if x.strip()]
    run_tracking(
        video_path=Path(args.video),
        weights_path=Path(args.weights),
        calib_json=Path(args.calibration),
        output_csv=Path(args.output_csv),
        sample_frame_out=Path(args.sample_frame) if args.sample_frame else None,
        summary_json=Path(args.summary_json) if args.summary_json else None,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
        sample_fps=args.sample_fps,
        imgsz=args.imgsz,
        conf_player=args.conf_player,
        conf_feet=args.conf_feet,
        player_near_game1=args.player_near,
        player_far_game1=args.player_far,
        swap_times_sec=swaps,
    )


if __name__ == "__main__":
    main()
