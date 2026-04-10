import argparse
import json
import random
import shutil
from pathlib import Path


CLASS_NAMES = [
    "crease",
    "crescent_gap",
    "inclusion",
    "oil_spot",
    "punching_hole",
    "rolled_pit",
    "silk_spot",
    "waist_folding",
    "water_spot",
    "welding_line",
]

CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert GC10-DET annotations to YOLO detection format."
    )
    parser.add_argument("--images-dir", type=str, required=True, help="Path to image folder")
    parser.add_argument("--ann-dir", type=str, required=True, help="Path to annotation folder")
    parser.add_argument("--out-dir", type=str, required=True, help="Output YOLO dataset folder")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def normalize_label(label: str) -> str:
    return label.strip().lower().replace(" ", "_").replace("-", "_")


def box_to_yolo(x1, y1, x2, y2, img_w, img_h):
    x1 = clamp(float(x1), 0, img_w - 1)
    y1 = clamp(float(y1), 0, img_h - 1)
    x2 = clamp(float(x2), 0, img_w - 1)
    y2 = clamp(float(y2), 0, img_h - 1)

    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    bw = right - left
    bh = bottom - top

    if bw <= 0 or bh <= 0:
        return None

    xc = left + bw / 2.0
    yc = top + bh / 2.0

    return (
        xc / img_w,
        yc / img_h,
        bw / img_w,
        bh / img_h,
    )


def polygon_to_box(points):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def convert_annotation(json_path: Path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    img_w = int(data["size"]["width"])
    img_h = int(data["size"]["height"])
    objects = data.get("objects", [])

    yolo_lines = []
    unknown_labels = set()

    for obj in objects:
        label = normalize_label(obj.get("classTitle", ""))
        geometry_type = obj.get("geometryType", "")
        points = obj.get("points", {})
        exterior = points.get("exterior", [])

        if label not in CLASS_TO_ID:
            unknown_labels.add(label)
            continue

        if not exterior:
            continue

        if geometry_type == "rectangle":
            if len(exterior) < 2:
                continue
            x1, y1 = exterior[0]
            x2, y2 = exterior[1]
        else:
            x1, y1, x2, y2 = polygon_to_box(exterior)

        yolo_box = box_to_yolo(x1, y1, x2, y2, img_w, img_h)
        if yolo_box is None:
            continue

        class_id = CLASS_TO_ID[label]
        xc, yc, bw, bh = yolo_box
        yolo_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return yolo_lines, unknown_labels


def ensure_output_dirs(out_dir: Path):
    for p in [
        out_dir / "images" / "train",
        out_dir / "images" / "val",
        out_dir / "labels" / "train",
        out_dir / "labels" / "val",
    ]:
        p.mkdir(parents=True, exist_ok=True)


def find_image_for_annotation(images_dir: Path, ann_file: Path):
    base_name = ann_file.name
    if base_name.endswith(".json"):
        base_name = base_name[:-5]

    candidate = images_dir / base_name
    if candidate.exists():
        return candidate

    return None


def main():
    args = parse_args()

    images_dir = Path(args.images_dir)
    ann_dir = Path(args.ann_dir)
    out_dir = Path(args.out_dir)

    if not images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"Annotation dir not found: {ann_dir}")

    ensure_output_dirs(out_dir)

    ann_files = sorted(ann_dir.glob("*.json"))
    if not ann_files:
        raise FileNotFoundError(f"No .json annotation files found in: {ann_dir}")

    pairs = []
    missing_images = []

    for ann_file in ann_files:
        image_path = find_image_for_annotation(images_dir, ann_file)
        if image_path is None:
            missing_images.append(ann_file.name)
            continue
        pairs.append((image_path, ann_file))

    print(f"Found annotations: {len(ann_files)}")
    print(f"Matched image/annotation pairs: {len(pairs)}")
    print(f"Missing matching images: {len(missing_images)}")

    random.seed(args.seed)
    random.shuffle(pairs)

    n_val = max(1, int(len(pairs) * args.val_ratio))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    print(f"Train pairs: {len(train_pairs)}")
    print(f"Val pairs:   {len(val_pairs)}")

    all_unknown_labels = set()

    for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs)]:
        for image_path, ann_path in split_pairs:
            yolo_lines, unknown_labels = convert_annotation(ann_path)
            all_unknown_labels.update(unknown_labels)

            out_image = out_dir / "images" / split_name / image_path.name
            out_label = out_dir / "labels" / split_name / f"{image_path.stem}.txt"

            shutil.copy2(image_path, out_image)
            out_label.write_text("\n".join(yolo_lines), encoding="utf-8")

    data_yaml = f"""path: {out_dir.resolve().as_posix()}
train: images/train
val: images/val

names:
  0: crease
  1: crescent_gap
  2: inclusion
  3: oil_spot
  4: punching_hole
  5: rolled_pit
  6: silk_spot
  7: waist_folding
  8: water_spot
  9: welding_line
"""
    (out_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    print("\nDone.")
    print(f"YOLO dataset written to: {out_dir.resolve()}")
    print(f"data.yaml written to: {(out_dir / 'data.yaml').resolve()}")

    if all_unknown_labels:
        print("\nUnknown labels found:")
        for label in sorted(all_unknown_labels):
            print(f"  - {label}")
    else:
        print("\nAll labels matched expected GC10 classes.")


if __name__ == "__main__":
    main()