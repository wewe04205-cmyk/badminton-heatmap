"""Train and evaluate YOLOv8n (`player` + `feet`) 100% FROM SCRATCH (`yolov8n.yaml`, `pretrained=False`).

NO pretrained `.pt` weights and NO pose estimation libraries (MediaPipe/OpenPose/YOLO-Pose) are used.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


def benchmark_fps(model: YOLO, image_dir: Path, imgsz: int, max_imgs: int = 25) -> float:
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
    model.predict(loaded[0], imgsz=imgsz, verbose=False)
    t0 = time.perf_counter()
    for im in loaded:
        model.predict(im, imgsz=imgsz, verbose=False)
    elapsed = time.perf_counter() - t0
    return round(len(loaded) / max(elapsed, 1e-6), 2)


def render_results_png(csv_path: Path, out_png: Path, title_suffix: str = "From Scratch") -> None:
    """Render a crisp 2x3 matplotlib training curve summary from Ultralytics `results.csv`."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    ep = df["epoch"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), dpi=180)
    fig.patch.set_facecolor("white")

    def plot_panel(ax, ys, labels, title, ylabel, colors):
        for y, lbl, col in zip(ys, labels, colors):
            if y in df.columns:
                ax.plot(ep, df[y], lw=2.0, label=lbl, color=col)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#124230")
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)

    plot_panel(axes[0, 0], ["train/box_loss", "val/box_loss"], ["Train", "Val"], "Box Loss", "Loss", ["#2a9d8f", "#e76f51"])
    plot_panel(axes[0, 1], ["train/cls_loss", "val/cls_loss"], ["Train", "Val"], "Classification Loss", "Loss", ["#2a9d8f", "#e76f51"])
    plot_panel(axes[0, 2], ["train/dfl_loss", "val/dfl_loss"], ["Train", "Val"], "DFL Loss", "Loss", ["#2a9d8f", "#e76f51"])
    plot_panel(axes[1, 0], ["metrics/precision(B)"], ["Precision"], "Validation Precision", "Score", ["#1d3557"])
    plot_panel(axes[1, 1], ["metrics/recall(B)"], ["Recall"], "Validation Recall", "Score", ["#457b9d"])
    plot_panel(axes[1, 2], ["metrics/mAP50(B)", "metrics/mAP50-95(B)"], ["mAP@50", "mAP@50-95"], "Validation mAP", "Score", ["#2a9d8f", "#e63946"])
    for ax in axes[1, :]:
        ax.set_ylim(0.0, 1.03)

    fig.suptitle(f"Quá trình huấn luyện YOLOv8n ({title_suffix} — pretrained=False, 2 lớp: player + feet)", fontsize=12.5, fontweight="bold", color="#124230", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8n (player + feet) strictly FROM SCRATCH.")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8n.yaml", help="Architecture YAML config (default: yolov8n.yaml)")
    parser.add_argument("--epochs", type=int, default=150, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader workers")
    parser.add_argument("--device", default="cpu", help="'cpu' or '0' for GPU")
    parser.add_argument("--project", required=True, help="Runs output directory")
    parser.add_argument("--name", default="badminton_yolov8n_scratch", help="Run name")
    parser.add_argument("--export-best", required=True, help="Path to copy best.pt")
    parser.add_argument("--results-dir", required=True, help="Repo directory for plots and metrics_summary.json")
    parser.add_argument("--skip-train", action="store_true", help="Only evaluate existing --export-best weights")
    parser.add_argument("--results-csv", default=None, help="Optional existing results.csv path to plot")
    args = parser.parse_args()

    t_start = time.perf_counter()
    run_dir = Path(args.project) / args.name
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_train:
        # Build architecture ONLY (random weight initialization, ZERO pretrained weights!)
        model = YOLO(args.model)
        model.train(
            data=args.data,
            pretrained=False,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=args.project,
            name=args.name,
            exist_ok=True,
            patience=35,
            fliplr=0.5,
            flipud=0.0,     # Court is never upside-down
            degrees=0.0,    # Keep horizon upright
            translate=0.05,
            scale=0.35,
            hsv_h=0.015,
            hsv_s=0.4,
            hsv_v=0.25,
            mosaic=0.8,
            close_mosaic=15,
            plots=True,
            seed=42,
            cache=False,
        )
        best_pt = run_dir / "weights" / "best.pt"
        Path(args.export_best).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, args.export_best)
        train_minutes = round((time.perf_counter() - t_start) / 60.0, 2)
        csv_src = run_dir / "results.csv"
    else:
        train_minutes = 0.0
        csv_src = Path(args.results_csv) if args.results_csv else (res_dir / "results.csv")

    best_model = YOLO(str(args.export_best))
    names = {int(k): str(v) for k, v in best_model.names.items()}

    val_res = best_model.val(data=args.data, split="val", imgsz=args.imgsz, device=args.device, plots=True, verbose=False)
    val_metrics = extract_metrics(val_res, names)

    data_text = Path(args.data).read_text(encoding="utf-8")
    test_metrics = None
    data_root = Path(args.data).parent
    if "test:" in data_text and (data_root / "images" / "test").exists():
        test_res = best_model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device, plots=True, verbose=False)
        test_metrics = extract_metrics(test_res, names)

    val_fps = benchmark_fps(best_model, data_root / "images" / "val", imgsz=args.imgsz, max_imgs=25)

    if csv_src.exists():
        if csv_src.resolve() != (res_dir / "results.csv").resolve():
            shutil.copy2(csv_src, res_dir / "results.csv")
        render_results_png(res_dir / "results.csv", res_dir / "results.png", title_suffix=f"{args.model}, From Scratch")

    for fname in ("confusion_matrix.svg", "confusion_matrix_normalized.svg", "BoxPR_curve.svg", "BoxF1_curve.svg", "val_batch0_pred.jpg", "val_batch0_labels.jpg"):
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, res_dir / fname)

    weight_mb = round(Path(args.export_best).stat().st_size / (1024 * 1024), 2)
    summary = {
        "architecture": f"{args.model} (trained from scratch, pretrained=False)",
        "base_model": args.model,
        "pretrained": False,
        "exported_weights": "models/best.pt",
        "weights_size_mb": weight_mb,
        "imgsz": args.imgsz,
        "epochs_configured": args.epochs,
        "batch": args.batch,
        "device": args.device,
        "train_time_minutes": train_minutes,
        "inference_fps_cpu": val_fps,
        "classes": names,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (res_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== FROM-SCRATCH MODEL EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
