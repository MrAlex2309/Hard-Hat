"""
convert_dataset.py
------------------
Converts a Pascal VOC (XML) annotated dataset to YOLO format.

Usage:
    python convert_dataset.py --input raw_dataset/ --output dataset_yolo/ --split 0.8 0.1 0.1

YOLO label format (per line):
    class_id  x_center  y_center  width  height   (all normalized 0–1)
"""

import os
import shutil
import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm


# ── Class mapping ──────────────────────────────────────────────────────────────
CLASS_NAMES = {
    "helmet": 0,
    "head":   1,
    "person": 2,
}


def parse_xml_annotation(xml_path: Path) -> dict:
    """Parse a Pascal VOC XML annotation file and return image info + boxes."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)
    img_filename = root.find("filename").text

    boxes = []
    for obj in root.findall("object"):
        class_name = obj.find("name").text.lower().strip()
        if class_name not in CLASS_NAMES:
            print(f"  [SKIP] Unknown class '{class_name}' in {xml_path.name}")
            continue

        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        # Convert to YOLO normalized format
        x_center = (xmin + xmax) / 2 / img_w
        y_center = (ymin + ymax) / 2 / img_h
        width    = (xmax - xmin) / img_w
        height   = (ymax - ymin) / img_h

        # Clamp to [0, 1]
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width    = max(0.0, min(1.0, width))
        height   = max(0.0, min(1.0, height))

        boxes.append({
            "class_id": CLASS_NAMES[class_name],
            "x_center": x_center,
            "y_center": y_center,
            "width":    width,
            "height":   height,
        })

    return {
        "filename": img_filename,
        "img_w": img_w,
        "img_h": img_h,
        "boxes": boxes,
    }


def write_yolo_label(label_path: Path, boxes: list):
    """Write YOLO-format label file."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, "w") as f:
        for b in boxes:
            f.write(
                f"{b['class_id']} {b['x_center']:.6f} {b['y_center']:.6f} "
                f"{b['width']:.6f} {b['height']:.6f}\n"
            )


def convert_dataset(input_dir: str, output_dir: str, split: tuple):
    input_path  = Path(input_dir)
    output_path = Path(output_dir)

    # Locate annotations and images directories
    ann_dir = input_path / "annotations"
    img_dir = input_path / "images"

    if not ann_dir.exists():
        raise FileNotFoundError(f"Annotations folder not found: {ann_dir}")
    if not img_dir.exists():
        raise FileNotFoundError(f"Images folder not found: {img_dir}")

    xml_files = sorted(ann_dir.glob("*.xml"))
    if not xml_files:
        raise ValueError(f"No XML annotation files found in {ann_dir}")

    print(f"Found {len(xml_files)} annotation files.")

    # Shuffle and split
    random.seed(42)
    random.shuffle(xml_files)

    train_ratio, val_ratio, test_ratio = split
    n = len(xml_files)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    splits = {
        "train": xml_files[:n_train],
        "val":   xml_files[n_train:n_train + n_val],
        "test":  xml_files[n_train + n_val:],
    }

    stats = {"train": 0, "val": 0, "test": 0, "skipped": 0}

    for split_name, files in splits.items():
        img_out_dir   = output_path / "images" / split_name
        label_out_dir = output_path / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        label_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing {split_name} ({len(files)} files)...")

        for xml_path in tqdm(files, desc=split_name):
            try:
                annotation = parse_xml_annotation(xml_path)
            except Exception as e:
                print(f"  [ERROR] Parsing {xml_path.name}: {e}")
                stats["skipped"] += 1
                continue

            if not annotation["boxes"]:
                stats["skipped"] += 1
                continue

            # Find source image (try common extensions)
            src_image = None
            for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
                candidate = img_dir / (xml_path.stem + ext)
                if candidate.exists():
                    src_image = candidate
                    break

            if src_image is None:
                # Try using filename from annotation
                candidate = img_dir / annotation["filename"]
                if candidate.exists():
                    src_image = candidate

            if src_image is None:
                print(f"  [WARN] Image not found for {xml_path.name}, skipping.")
                stats["skipped"] += 1
                continue

            # Copy image
            dst_image = img_out_dir / src_image.name
            shutil.copy2(src_image, dst_image)

            # Write label
            label_path = label_out_dir / (xml_path.stem + ".txt")
            write_yolo_label(label_path, annotation["boxes"])
            stats[split_name] += 1

    # Summary
    print("\n" + "=" * 50)
    print("Conversion complete!")
    print(f"  Train:   {stats['train']} samples")
    print(f"  Val:     {stats['val']} samples")
    print(f"  Test:    {stats['test']} samples")
    print(f"  Skipped: {stats['skipped']} files")
    print(f"\nOutput saved to: {output_path.resolve()}")

    # Print class distribution info
    print("\nClass IDs:")
    for name, idx in CLASS_NAMES.items():
        print(f"  {idx}: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Pascal VOC dataset to YOLO format.")
    parser.add_argument("--input",  type=str, default="raw_dataset/",   help="Input dataset root directory")
    parser.add_argument("--output", type=str, default="dataset_yolo/",  help="Output YOLO dataset directory")
    parser.add_argument("--split",  type=float, nargs=3, default=[0.8, 0.1, 0.1],
                        help="Train/val/test split ratios (must sum to 1.0)")
    args = parser.parse_args()

    total = sum(args.split)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    convert_dataset(args.input, args.output, tuple(args.split))
