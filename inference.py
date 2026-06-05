import argparse
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
 
 
# ── Constants ──────────────────────────────────────────────────────────────────
CLASS_NAMES  = {0: "helmet", 1: "head", 2: "person"}
CLASS_COLORS = {
    0: (50,  205, 50),   # helmet  → green
    1: (0,   0,   255),  # head    → red   (safety concern)
    2: (255, 165,  0),   # person  → orange
}
DEFAULT_CONF  = 0.35
DEFAULT_IOU   = 0.45
DEFAULT_IMGSZ = 640
 
 
def draw_detections(frame: np.ndarray, results) -> np.ndarray:
    """Draw bounding boxes and labels onto a frame."""
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
 
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            class_id = int(box.cls[0])
            conf     = float(box.conf[0])
            label    = CLASS_NAMES.get(class_id, "unknown")
            color    = CLASS_COLORS.get(class_id, (200, 200, 200))
 
            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
 
            # Label background
            text = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                frame, text, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
            )
 
    return frame
 
 
def run_inference(args):
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights}\n"
            "Run train.py first or supply a --weights path."
        )
 
    model  = YOLO(str(weights))
    source = args.source
 
    # Determine if source is numeric (webcam device index)
    try:
        source = int(source)
        is_cam = True
    except ValueError:
        is_cam = Path(source).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
 
    print(f"Running inference on: {args.source}")
    print(f"  Weights : {weights}")
    print(f"  Conf    : {args.conf}")
    print(f"  IoU     : {args.iou}")
 
    if isinstance(source, int) or is_cam:
        # ── Video / webcam ───────────────────────────────────────────────────
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
 
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS) or 30
 
        writer = None
        if args.save and not isinstance(source, int):
            out_path = Path("runs/inference") / (Path(str(source)).stem + "_detected.mp4")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
            print(f"  Saving to: {out_path}")
 
        print("Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
 
            results = model(
                frame,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                verbose=False,
            )
 
            frame = draw_detections(frame, results)
 
            if args.show or isinstance(source, int):
                cv2.imshow("Hard Hat Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
 
            if writer:
                writer.write(frame)
 
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
 
    else:
        # ── Image(s) ─────────────────────────────────────────────────────────
        results = model(
            source,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            save=args.save,
            project="runs/inference",
            name="images",
            exist_ok=True,
        )
 
        print(f"\nDetections summary:")
        for r in results:
            n_helmet = sum(1 for c in r.boxes.cls.tolist() if int(c) == 0) if r.boxes else 0
            n_head   = sum(1 for c in r.boxes.cls.tolist() if int(c) == 1) if r.boxes else 0
            n_person = sum(1 for c in r.boxes.cls.tolist() if int(c) == 2) if r.boxes else 0
            print(f"  {Path(r.path).name}: helmets={n_helmet}, heads={n_head}, persons={n_person}")
 
        if args.save:
            print("\nResults saved to: runs/inference/images/")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 inference for hard hat detection.")
    parser.add_argument("--source",  type=str, required=True, help="Image/video path or webcam index (0)")
    parser.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt")
    parser.add_argument("--conf",    type=float, default=DEFAULT_CONF, help="Confidence threshold")
    parser.add_argument("--iou",     type=float, default=DEFAULT_IOU,  help="NMS IoU threshold")
    parser.add_argument("--imgsz",   type=int,   default=DEFAULT_IMGSZ)
    parser.add_argument("--save",    action="store_true", help="Save output images/video")
    parser.add_argument("--show",    action="store_true", help="Display output window (video)")
    args = parser.parse_args()
 
    run_inference(args)