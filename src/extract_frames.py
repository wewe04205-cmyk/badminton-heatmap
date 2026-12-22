"""Extract evenly spaced frames from badminton match videos using OpenCV.

Designed to be simple and reusable by all 4 team members when building the
training dataset (~100-150 frames per member).

Example:
    python src/extract_frames.py --video match.mp4 --output data/frames --prefix tv1 --count 120
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def write_image_safe(path: Path, image, quality: int = 95) -> bool:
    """Save image reliably on Windows paths containing Unicode characters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    prefix: str = "tv1",
    target_images: int = 120,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    quality: int = 95,
) -> list[Path]:
    """Extract `target_images` evenly distributed frames from [start_sec, end_sec]."""
    video_path = Path(video_path)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Video has no readable frames: {video_path}")

    duration_sec = total_frames / fps
    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = total_frames if end_sec is None else min(total_frames, int(round(end_sec * fps)))
    span = end_frame - start_frame
    if span <= 0:
        cap.release()
        raise ValueError(f"Invalid range [{start_sec}, {end_sec}] for video of {duration_sec:.1f}s")

    target_images = min(target_images, span)
    step = max(1, span // target_images)
    offset = step // 2

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    print(
        f"[{prefix}] {video_path.name}: {duration_sec:.1f}s ({fps:.2f} FPS), "
        f"extracting {target_images} frames every ~{step / fps:.2f}s"
    )

    saved_paths: list[Path] = []
    local_idx = 0
    while len(saved_paths) < target_images and (start_frame + local_idx) < end_frame:
        if not cap.grab():
            break
        if local_idx % step == offset:
            ret, frame = cap.retrieve()
            if ret and frame is not None:
                img_file = out_path / f"{prefix}_{len(saved_paths) + 1:04d}.jpg"
                if write_image_safe(img_file, frame, quality=quality):
                    saved_paths.append(img_file)
        local_idx += 1

    cap.release()
    print(f"[{prefix}] Saved {len(saved_paths)} images -> {out_path.resolve()}")
    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract evenly spaced frames from a badminton video.")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--output", required=True, help="Directory to save extracted frames")
    parser.add_argument("--prefix", default="tv1", help="Filename prefix per member (tv1..tv4)")
    parser.add_argument("--count", type=int, default=120, help="Target number of frames to extract")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument("--end", type=float, default=None, help="End time in seconds (optional)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (1-100)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract_frames(
        video_path=args.video,
        output_dir=args.output,
        prefix=args.prefix,
        target_images=args.count,
        start_sec=args.start,
        end_sec=args.end,
        quality=args.quality,
    )
