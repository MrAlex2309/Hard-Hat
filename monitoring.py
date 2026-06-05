import argparse
import time
from pathlib import Path
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO


# ── Configuration ──────────────────────────────────────────────────────────────
CLASS_HELMET = 0
CLASS_HEAD   = 1
CLASS_PERSON = 2

COLORS = {
    "safe":      (50, 205,  50),    # green
    "violation": (0,   0,  255),    # red
    "person":    (255, 165,  0),    # orange
    "overlay":   (0,   0,  180),    # dark blue overlay
}

VIOLATION_COOL_DOWN = 3.0  # seconds between repeated audio/log alerts
LOG_FILE = Path("runs/safety_log.txt")


def iou(boxA, boxB) -> float:
    """Compute Intersection over Union between two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)


def center_distance(boxA, boxB) -> float:
    """Euclidean distance between box centers."""
    cxA = (boxA[0] + boxA[2]) / 2
    cyA = (boxA[1] + boxA[3]) / 2
    cxB = (boxB[0] + boxB[2]) / 2
    cyB = (boxB[1] + boxB[3]) / 2
    return ((cxA - cxB) ** 2 + (cyA - cyB) ** 2) ** 0.5


def check_violations(detections: dict) -> list:
    """
    Given detected boxes per class, return list of violation boxes.

    A violation occurs when:
      1. A 'head' (bare) box is detected (explicit no-helmet label).
      2. A 'person' box does not have a 'helmet' sufficiently nearby/overlapping.
    """
    violations = []
    helmets = detections.get(CLASS_HELMET, [])
    heads   = detections.get(CLASS_HEAD,   [])
    persons = detections.get(CLASS_PERSON, [])

    # Rule 1: bare head explicitly detected
    for hbox in heads:
        violations.append(hbox)

    # Rule 2: person with no overlapping helmet
    for pbox in persons:
        p_h = pbox[3] - pbox[1]  # person height (for relative distance)

        has_helmet = False
        for helmet_box in helmets:
            # Check IoU or proximity (helmet usually at top of person box)
            if iou(pbox, helmet_box) > 0.01:
                has_helmet = True
                break
            dist = center_distance(pbox, helmet_box)
            if dist < p_h * 0.5:  # helmet within top half of person height
                has_helmet = True
                break

        if not has_helmet:
            violations.append(pbox)

    return violations


def draw_hud(frame: np.ndarray, violation_count: int, total_persons: int,
             fps: float, frame_count: int) -> np.ndarray:
    """Draw a semi-transparent HUD overlay on the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Top bar
    cv2.rectangle(overlay, (0, 0), (w, 48), (20, 20, 30), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

    # Title
    cv2.putText(frame, "SAFETY MONITOR", (12, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 220, 255), 1, cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    # Stats (bottom bar)
    cv2.rectangle(frame, (0, h - 44), (w, h), (20, 20, 30), -1)
    status_text  = f"Persons: {total_persons}"
    violate_text = f"Violations: {violation_count}"
    color = (0, 50, 255) if violation_count > 0 else (50, 200, 50)

    cv2.putText(frame, status_text, (12, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, violate_text, (w // 2 - 60, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Frame: {frame_count}", (w - 130, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    return frame


def draw_alert_banner(frame: np.ndarray) -> np.ndarray:
    """Draw a flashing red ALERT banner when violations are detected."""
    h, w = frame.shape[:2]
    t = time.time()
    # Flash every 0.5 s
    if int(t * 2) % 2 == 0:
        cv2.rectangle(frame, (0, 52), (w, 100), (0, 0, 200), -1)
        cv2.putText(frame, "⚠  NO HELMET DETECTED — SAFETY VIOLATION  ⚠",
                    (w // 2 - 280, 84),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def log_violation(count: int):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a") as f:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{ts}] VIOLATION — {count} worker(s) without helmet\n")


def run_monitor(args):
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights}\nRun train.py first."
        )

    model = YOLO(str(weights))

    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30

    writer = None
    if args.save and not isinstance(source, int):
        out_path = Path("runs/safety") / (Path(str(args.source)).stem + "_monitor.mp4")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_in, (width, height))
        print(f"Saving output to: {out_path}")

    print("Safety monitor running. Press 'q' to quit.")

    frame_count    = 0
    fps_times      = deque(maxlen=30)
    last_alert_t   = 0
    total_violations = 0

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # ── Inference ──────────────────────────────────────────────────────────
        results = model(
            frame,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            verbose=False,
        )

        # ── Parse detections ───────────────────────────────────────────────────
        detections = {CLASS_HELMET: [], CLASS_HEAD: [], CLASS_PERSON: []}
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                coords = list(map(int, box.xyxy[0].tolist()))
                if cls_id in detections:
                    detections[cls_id].append(coords)

        # ── Safety check ───────────────────────────────────────────────────────
        violation_boxes = check_violations(detections)
        total_persons   = len(detections[CLASS_PERSON]) + len(detections[CLASS_HEAD])

        # ── Draw safe boxes ────────────────────────────────────────────────────
        for hbox in detections[CLASS_HELMET]:
            cv2.rectangle(frame, (hbox[0], hbox[1]), (hbox[2], hbox[3]),
                          COLORS["safe"], 2)
            cv2.putText(frame, "helmet", (hbox[0], hbox[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["safe"], 1)

        for pbox in detections[CLASS_PERSON]:
            cv2.rectangle(frame, (pbox[0], pbox[1]), (pbox[2], pbox[3]),
                          COLORS["person"], 2)

        # ── Draw violation boxes ───────────────────────────────────────────────
        for vbox in violation_boxes:
            cv2.rectangle(frame, (vbox[0], vbox[1]), (vbox[2], vbox[3]),
                          COLORS["violation"], 3)
            cv2.putText(frame, "NO HELMET!", (vbox[0], vbox[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["violation"], 2)

        # ── FPS ────────────────────────────────────────────────────────────────
        fps_times.append(time.time() - t0)
        fps = 1.0 / (sum(fps_times) / len(fps_times))

        # ── HUD / Banner ───────────────────────────────────────────────────────
        frame = draw_hud(frame, len(violation_boxes), total_persons, fps, frame_count)
        if violation_boxes:
            frame = draw_alert_banner(frame)

            now = time.time()
            if now - last_alert_t > VIOLATION_COOL_DOWN:
                total_violations += len(violation_boxes)
                log_violation(len(violation_boxes))
                print(f"[ALERT] Frame {frame_count}: {len(violation_boxes)} violation(s) — no helmet detected!")
                last_alert_t = now

        # ── Display / Save ─────────────────────────────────────────────────────
        cv2.imshow("Safety Monitor", frame)
        if writer:
            writer.write(frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\nSession summary: {total_violations} total violations logged.")
    print(f"Log saved to: {LOG_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time hard hat safety monitor.")
    parser.add_argument("--source",  type=str, required=True, help="Video source or webcam index")
    parser.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt")
    parser.add_argument("--conf",    type=float, default=0.35)
    parser.add_argument("--iou",     type=float, default=0.45)
    parser.add_argument("--imgsz",   type=int,   default=640)
    parser.add_argument("--save",    action="store_true", help="Save annotated output")
    args = parser.parse_args()

    run_monitor(args)