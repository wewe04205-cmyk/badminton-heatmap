"""Train and evaluate the custom 2-class YOLOv8 object detector (`player` + `feet`).

NOTE: Uses standard object detection (`yolov8n.pt` / `yolov8s.pt`) — NO pose estimation model.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def extract_metrics(val_result, names: dict[int, str]) -> dict:
    """Extract clean per-class and overall detection metrics from Ultralytics ValResults."""
    box = val_result.box
    summary = {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "per_class": {},
    }
    ap_class_index = list(getattr(box, "ap_class_index", []))
    for i, cls_id in enumerate(ap_class_index):
        cls_name = names.get(int(cls_id), str(cls_id))
        p_i = float(box.p[i]) if i < len(box.p) else 0.0
        r_i = float(box.r[i]) if i < len(box.r) else 0.0
        ap50_i = float(box.ap50[i]) if i < len(box.ap50) else 0.0
        ap_i = float(box.ap[i]) if i < len(box.ap) else 0.0
        summary["per_class"][cls_name] = {
            "precision": round(p_i, 4),
            "recall": round(r_i, 4),
            "mAP50": round(ap50_i, 4),
            "mAP50_95": round(ap_i, 4),
        }
    return summary


def benchmark_fps(model: YOLO, image_dir: Path, imgsz: int, max_imgs: int = 30) -> float:
    """Measure real inference FPS on the current device."""
    imgs = sorted(image_dir.glob("*.jpg"))[:max_imgs]
    if not imgs:
        return 0.0
    loaded = []
    for p in imgs:
        data = np.fromfile(str(p), dtype=np.uint8)
        im = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if im is not None:
            loaded.append(im)
    if not loaded:
        return 0.0
    # Warmup
    model.predict(loaded[0], imgsz=imgsz, verbose=False)
    t0 = time.perf_counter()
    for im in loaded:
        model.predict(im, imgsz=imgsz, verbose=False)
    elapsed = time.perf_counter() - t0
    return round(len(loaded) / max(elapsed, 1e-6), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom 2-class YOLOv8 (player + feet) detector.")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained base detector weights (e.g., yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=35, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=416, help="Training image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader workers")
    parser.add_argument("--device", default="cpu", help="'cpu' or '0' for GPU")
    parser.add_argument("--project", required=True, help="Runs output directory")
    parser.add_argument("--name", default="badminton_player_feet", help="Run name")
    parser.add_argument("--export-best", required=True, help="Path to copy best.pt")
    parser.add_argument("--results-dir", required=True, help="Repo directory for plots and metrics_summary.json")
    parser.add_argument("--skip-train", action="store_true", help="Only evaluate existing --export-best weights")
    args = parser.parse_args()

    t_start = time.perf_counter()
    run_dir = Path(args.project) / args.name

    if not args.skip_train:
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=args.project,
            name=args.name,
            exist_ok=True,
            patience=12,
            fliplr=0.5,
            flipud=0.0,     # Court is never upside-down
            degrees=0.0,    # Keep horizon upright
            translate=0.05,
            scale=0.35,
            hsv_h=0.015,
            hsv_s=0.4,
            hsv_v=0.25,
            mosaic=0.5,
            close_mosaic=8,
            plots=True,
            seed=42,
            cache=False,
        )
        best_pt = run_dir / "weights" / "best.pt"
        Path(args.export_best).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, args.export_best)
        train_minutes = round((time.perf_counter() - t_start) / 60.0, 2)
    else:
        best_pt = Path(args.export_best)
        train_minutes = 0.0

    best_model = YOLO(str(args.export_best))
    names = {int(k): str(v) for k, v in best_model.names.items()}

    # Evaluate on validation split
    val_res = best_model.val(data=args.data, split="val", imgsz=args.imgsz, device=args.device, plots=True, verbose=False)
    val_metrics = extract_metrics(val_res, names)

    # Evaluate on independent test split if configured in data.yaml
    data_text = Path(args.data).read_text(encoding="utf-8")
    test_metrics = None
    data_root = Path(args.data).parent
    if "test:" in data_text and (data_root / "images" / "test").exists():
        test_res = best_model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device, plots=True, verbose=False)
        test_metrics = extract_metrics(test_res, names)

    val_fps = benchmark_fps(best_model, data_root / "images" / "val", imgsz=args.imgsz, max_imgs=25)

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    # Copy key Ultralytics training plots into repo outputs/training_results/
    for fname in ("results.png", "results.csv", "confusion_matrix.png", "confusion_matrix_normalized.png",
                  "BoxPR_curve.png", "PR_curve.png", "BoxF1_curve.png", "F1_curve.png", "val_batch0_pred.jpg", "val_batch0_labels.jpg"):
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, res_dir / fname)

    weight_mb = round(Path(args.export_best).stat().st_size / (1024 * 1024), 2)
    summary = {
        "base_model": args.model,
        "exported_weights": str(args.export_best),
        "weights_size_mb": weight_mb,
        "imgsz": args.imgsz,
        "epochs_configured": args.epochs,
        "batch": args.batch,
        "device": args.device,
        "train_time_minutes": train_minutes,
        "inference_fps": val_fps,
        "classes": names,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (res_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== MODEL EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
