"""
train.py
--------
Train a YOLOv8 model on the hard hat detection dataset.

Usage:
    python train.py
    python train.py --model yolov8s --epochs 100 --batch 32
    python train.py --resume runs/detect/train/weights/last.pt
"""

import argparse
import os
from pathlib import Path
from ultralytics import YOLO


# ── Defaults ───────────────────────────────────────────────────────────────────
DEFAULT_MODEL  = "yolov8n.pt"   # nano — fastest; swap to yolov8s/m/l/x for accuracy
DEFAULT_DATA   = "data.yaml"
DEFAULT_EPOCHS = 50
DEFAULT_IMGSZ  = 640
DEFAULT_BATCH  = 16
DEFAULT_LR     = 0.01
DEFAULT_DEVICE = "0"            # GPU 0; use "cpu" if no GPU available


def train(args):
    print("=" * 60)
    print("  Hard Hat Detection — YOLOv8 Training")
    print("=" * 60)
    print(f"  Model  : {args.model}")
    print(f"  Data   : {args.data}")
    print(f"  Epochs : {args.epochs}")
    print(f"  ImgSz  : {args.imgsz}")
    print(f"  Batch  : {args.batch}")
    print(f"  Device : {args.device}")
    print("=" * 60)

    # Load model (pretrained or resume)
    if args.resume:
        print(f"\nResuming training from: {args.resume}")
        model = YOLO(args.resume)
    else:
        model = YOLO(args.model)

    # Train
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr,
        device=args.device,
        project="runs/detect",
        name="train",
        exist_ok=True,
        # Augmentation
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        # Logging
        plots=True,
        save=True,
        save_period=10,    # save checkpoint every 10 epochs
        verbose=True,
    ) 
    best_weights = Path("runs/detect/train/weights/best.pt")
    print("\n" + "=" * 60)
    print("Training complete!")
    if best_weights.exists():
        print(f"Best weights saved to: {best_weights.resolve()}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 for hard hat detection.")
    parser.add_argument("--model",   type=str,   default=DEFAULT_MODEL,  help="YOLOv8 model variant (yolov8n/s/m/l/x.pt)")
    parser.add_argument("--data",    type=str,   default=DEFAULT_DATA,   help="Path to data.yaml")
    parser.add_argument("--epochs",  type=int,   default=DEFAULT_EPOCHS, help="Number of training epochs")
    parser.add_argument("--imgsz",   type=int,   default=DEFAULT_IMGSZ,  help="Input image size (pixels)")
    parser.add_argument("--batch",   type=int,   default=DEFAULT_BATCH,  help="Batch size")
    parser.add_argument("--lr",      type=float, default=DEFAULT_LR,     help="Initial learning rate")
    parser.add_argument("--device",  type=str,   default=DEFAULT_DEVICE, help="Device (0, 1, cpu)")
    parser.add_argument("--resume",  type=str,   default=None,           help="Resume training from checkpoint path")
    args = parser.parse_args()

    train(args)