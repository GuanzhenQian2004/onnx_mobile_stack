import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


GC10_CLASSES = [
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

CLASS_TO_ID = {name: i for i, name in enumerate(GC10_CLASSES)}


def parse_args():
    parser = argparse.ArgumentParser(description="Verify GC10 ONNX model and compare with ground truth.")
    parser.add_argument("model", type=str, help="Path to ONNX model")
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--ann-dir", type=str, default="", help="Path to GC10 annotation folder")
    parser.add_argument("--imgsz", type=int, default=640, help="Model input size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--save-dir", type=str, default="verify_outputs", help="Directory to save results")
    parser.add_argument("--show", action="store_true", help="Show result image in a window")
    return parser.parse_args()


def normalize_label(label: str) -> str:
    return label.strip().lower().replace(" ", "_").replace("-", "_")


def letterbox(image, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = image.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))

    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    dw /= 2
    dh /= 2

    resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, r, (dw, dh)


def preprocess(image_bgr, imgsz):
    img, ratio, dwdh = letterbox(image_bgr, (imgsz, imgsz))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_rgb = img_rgb.astype(np.float32) / 255.0
    img_rgb = np.transpose(img_rgb, (2, 0, 1))
    img_rgb = np.expand_dims(img_rgb, axis=0)
    return img_rgb, ratio, dwdh


def postprocess_detections(output, orig_shape, ratio, dwdh, conf_thres=0.25):
    preds = np.squeeze(output, axis=0)  # [N, 6]

    if preds.ndim != 2 or preds.shape[1] != 6:
        raise ValueError(f"Unexpected detection output shape: {preds.shape}")

    dw, dh = dwdh
    h, w = orig_shape[:2]

    detections = []
    for row in preds:
        x1, y1, x2, y2, score, class_id = row.tolist()

        if score < conf_thres:
            continue

        x1 = (x1 - dw) / ratio
        y1 = (y1 - dh) / ratio
        x2 = (x2 - dw) / ratio
        y2 = (y2 - dh) / ratio

        x1 = max(0.0, min(w - 1, x1))
        y1 = max(0.0, min(h - 1, y1))
        x2 = max(0.0, min(w - 1, x2))
        y2 = max(0.0, min(h - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "box": np.array([x1, y1, x2, y2], dtype=np.float32),
            "score": float(score),
            "class_id": int(class_id),
        })

    detections.sort(key=lambda d: d["score"], reverse=True)
    return detections


def load_ground_truth(image_path: Path, ann_dir: Path):
    ann_path = ann_dir / f"{image_path.name}.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    gt = []
    for obj in data.get("objects", []):
        label = normalize_label(obj.get("classTitle", ""))
        if label not in CLASS_TO_ID:
            continue

        exterior = obj.get("points", {}).get("exterior", [])
        if len(exterior) < 2:
            continue

        x1, y1 = exterior[0]
        x2, y2 = exterior[1]

        left = min(float(x1), float(x2))
        right = max(float(x1), float(x2))
        top = min(float(y1), float(y2))
        bottom = max(float(y1), float(y2))

        gt.append({
            "box": np.array([left, top, right, bottom], dtype=np.float32),
            "class_id": CLASS_TO_ID[label],
            "class_name": label,
        })

    return gt


def compute_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])

    union = area_a + area_b - inter + 1e-7
    return inter / union


def match_predictions_to_gt(preds, gts):
    matches = []
    used_gt = set()

    for pred_idx, pred in enumerate(preds):
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(gts):
            if gt_idx in used_gt:
                continue
            iou = compute_iou(pred["box"], gt["box"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0:
            used_gt.add(best_gt_idx)
            gt = gts[best_gt_idx]
            matches.append({
                "pred_idx": pred_idx,
                "gt_idx": best_gt_idx,
                "iou": best_iou,
                "pred_class_id": pred["class_id"],
                "gt_class_id": gt["class_id"],
                "pred_class_name": GC10_CLASSES[pred["class_id"]] if 0 <= pred["class_id"] < len(GC10_CLASSES) else f"class_{pred['class_id']}",
                "gt_class_name": gt["class_name"],
                "score": pred["score"],
                "class_match": pred["class_id"] == gt["class_id"],
            })

    return matches


def draw_boxes(image, boxes, color, prefix, include_score=False):
    vis = image.copy()

    for item in boxes:
        x1, y1, x2, y2 = item["box"].astype(int)
        class_id = item["class_id"]
        class_name = GC10_CLASSES[class_id] if 0 <= class_id < len(GC10_CLASSES) else f"class_{class_id}"

        if include_score:
            label = f"{prefix}: {class_name} {item['score']:.2f}"
        else:
            label = f"{prefix}: {class_name}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty1 = max(0, y1 - th - baseline - 4)
        ty2 = y1
        tx2 = min(vis.shape[1] - 1, x1 + tw + 4)

        cv2.rectangle(vis, (x1, ty1), (tx2, ty2), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return vis


def draw_combined(image, preds, gts):
    vis = image.copy()
    vis = draw_boxes(vis, gts, (255, 0, 0), "GT", include_score=False)
    vis = draw_boxes(vis, preds, (0, 255, 0), "Pred", include_score=True)
    return vis


def save_match_report(path: Path, preds, gts, matches):
    lines = []
    lines.append(f"Predictions: {len(preds)}")
    lines.append(f"Ground truth boxes: {len(gts)}")
    lines.append(f"Matches: {len(matches)}")
    lines.append("")

    for i, m in enumerate(matches, start=1):
        lines.append(
            f"{i}. pred={m['pred_class_name']} gt={m['gt_class_name']} "
            f"score={m['score']:.3f} iou={m['iou']:.3f} class_match={m['class_match']}"
        )

    matched_gt = {m["gt_idx"] for m in matches}
    matched_pred = {m["pred_idx"] for m in matches}

    lines.append("")
    lines.append("Unmatched GT:")
    for i, gt in enumerate(gts):
        if i not in matched_gt:
            lines.append(f"  - {gt['class_name']} box={gt['box'].tolist()}")

    lines.append("")
    lines.append("Unmatched Predictions:")
    for i, pred in enumerate(preds):
        if i not in matched_pred:
            pred_name = GC10_CLASSES[pred["class_id"]] if 0 <= pred["class_id"] < len(GC10_CLASSES) else f"class_{pred['class_id']}"
            lines.append(
                f"  - {pred_name} score={pred['score']:.3f} box={pred['box'].tolist()}"
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()

    model_path = Path(args.model).resolve()
    image_path = Path(args.image).resolve()
    save_dir = Path(args.save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    print(f"Loading ONNX model... (providers: {providers})")
    session = ort.InferenceSession(str(model_path), providers=providers)

    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()

    print(f"Model input name: {input_meta.name}")
    print(f"Model input shape: {input_meta.shape}")
    print("Model outputs:")
    for out in output_meta:
        print(f"  - {out.name}: {out.shape}")

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    input_tensor, ratio, dwdh = preprocess(image_bgr, args.imgsz)

    print("\nRunning inference...")
    t0 = time.perf_counter()
    outputs = session.run(None, {input_meta.name: input_tensor})
    t1 = time.perf_counter()

    inference_ms = (t1 - t0) * 1000.0
    print(f"Inference time: {inference_ms:.2f} ms")

    preds = postprocess_detections(
        outputs[0],
        image_bgr.shape,
        ratio,
        dwdh,
        conf_thres=args.conf,
    )

    print(f"Predictions kept: {len(preds)}")

    gt = []
    matches = []
    if args.ann_dir:
        ann_dir = Path(args.ann_dir).resolve()
        gt = load_ground_truth(image_path, ann_dir)
        matches = match_predictions_to_gt(preds, gt)

        print(f"Ground truth boxes: {len(gt)}")
        print(f"Matches: {len(matches)}")
        for i, m in enumerate(matches[:20], start=1):
            print(
                f"{i:02d}. pred={m['pred_class_name']:<15} "
                f"gt={m['gt_class_name']:<15} "
                f"score={m['score']:.3f} iou={m['iou']:.3f} class_match={m['class_match']}"
            )

    pred_img = draw_boxes(image_bgr, preds, (0, 255, 0), "Pred", include_score=True)
    pred_path = save_dir / f"{image_path.stem}_pred.jpg"
    cv2.imwrite(str(pred_path), pred_img)

    if gt:
        gt_img = draw_boxes(image_bgr, gt, (255, 0, 0), "GT", include_score=False)
        gt_path = save_dir / f"{image_path.stem}_gt.jpg"
        cv2.imwrite(str(gt_path), gt_img)

        combined = draw_combined(image_bgr, preds, gt)
        combined_path = save_dir / f"{image_path.stem}_compare.jpg"
        cv2.imwrite(str(combined_path), combined)

        report_path = save_dir / f"{image_path.stem}_report.txt"
        save_match_report(report_path, preds, gt, matches)

        print(f"\nSaved GT image to:       {gt_path}")
        print(f"Saved compare image to:  {combined_path}")
        print(f"Saved report to:         {report_path}")

        show_img = combined
    else:
        show_img = pred_img

    print(f"Saved prediction image to: {pred_path}")

    if args.show:
        cv2.imshow("GC10 Compare Result", show_img)
        print("Press any key in the image window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()