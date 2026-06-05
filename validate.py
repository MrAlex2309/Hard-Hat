"""
validate.py
-----------
Validate the trained YOLOv8 model and print/save metrics.

Usage:
    python validate.py
    python validate.py --weights runs/detect/train/weights/best.pt --data data.yaml
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


CLASS_NAMES = ["helmet", "head", "person"]


def validate(args):
    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}\n"
            "Run train.py first or provide a valid --weights path."
        )

    print("=" * 60)
    print("  Hard Hat Detection — YOLOv8 Validation")
    print("=" * 60)
    print(f"  Weights : {weights_path}")
    print(f"  Data    : {args.data}")
    print(f"  ImgSz   : {args.imgsz}")
    print("=" * 60)

    model   = YOLO(str(weights_path))
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        plots=True,
        save_json=True,
        verbose=True,
    )

    # ── Pretty-print results ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  OVERALL METRICS")
    print("=" * 60)
    print(f"  mAP@50          : {metrics.box.map50:.4f}")
    print(f"  mAP@50-95       : {metrics.box.map:.4f}")
    print(f"  Precision (mean): {metrics.box.mp:.4f}")
    print(f"  Recall (mean)   : {metrics.box.mr:.4f}")

    print("\n  PER-CLASS METRICS")
    print("  " + "-" * 50)
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'AP@50':>10}")
    print("  " + "-" * 50)

    # Per-class AP
    if hasattr(metrics.box, "ap_class_index"):
        for i, class_idx in enumerate(metrics.box.ap_class_index):
            name      = CLASS_NAMES[class_idx] if class_idx < len(CLASS_NAMES) else str(class_idx)
            precision = metrics.box.p[i]  if len(metrics.box.p)  > i else 0
            recall    = metrics.box.r[i]  if len(metrics.box.r)  > i else 0
            ap50      = metrics.box.ap50[i] if len(metrics.box.ap50) > i else 0
            print(f"  {name:<12} {precision:>10.4f} {recall:>10.4f} {ap50:>10.4f}")

    print("=" * 60)
    print(f"\nValidation plots saved to: runs/detect/val/")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate YOLOv8 hard hat detection model.")
    parser.add_argument("--weights", type=str,   default="runs/detect/train/weights/best.pt")
    parser.add_argument("--data",    type=str,   default="data.yaml")
    parser.add_argument("--imgsz",   type=int,   default=640)
    parser.add_argument("--conf",    type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou",     type=float, default=0.6,  help="NMS IoU threshold")
    args = parser.parse_args()

    validate(args)