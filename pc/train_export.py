import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a YOLO detector with Ultralytics and export to ONNX."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26n.pt",
        help="Starting model weights or model config.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="gc10_yolo/data.yaml",
        help="Dataset config yaml. Example: gc10_yolo/data.yaml",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Use a CUDA device like '0' or 'cpu' as fallback.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size for training and export.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Training batch size.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs",
        help="Project directory for training outputs.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="gc10_defects",
        help="Run name.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Skip training and export from an existing .pt file.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="Path to an existing .pt file when using --export-only.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset version.",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export FP16 ONNX. Usually only use this when your environment supports it.",
    )
    return parser.parse_args()


def ensure_file_exists(path: Path, description: str):
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def export_onnx(weights_path: Path, imgsz: int, opset: int, half: bool):
    print(f"\n[3/3] Exporting ONNX from: {weights_path}")
    model = YOLO(str(weights_path))

    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        dynamic=False,
        simplify=True,
        opset=opset,
        half=half,
    )

    print(f"\nExport complete.")
    print(f"ONNX file: {exported}")
    return exported


def main():
    args = parse_args()

    if args.export_only:
        if not args.weights:
            raise ValueError("When using --export-only, you must provide --weights <path_to_pt>")

        weights_path = Path(args.weights).resolve()
        ensure_file_exists(weights_path, "Weights file")
        export_onnx(weights_path, args.imgsz, args.opset, args.half)
        return

    print("[1/3] Loading model...")
    model = YOLO(args.model)

    print("[2/3] Training model...")
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        pretrained=True,
        save=True,
        plots=True,
    )

    # This is the important fix:
    # Use Ultralytics' real output directory instead of guessing the path.
    save_dir = Path(results.save_dir).resolve()
    print(f"\nTraining output directory: {save_dir}")

    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"

    print(f"Expected best weights: {best_pt}")
    print(f"Expected last weights: {last_pt}")

    if best_pt.exists():
        chosen_weights = best_pt
        print("Using best.pt for export.")
    elif last_pt.exists():
        chosen_weights = last_pt
        print("best.pt not found. Falling back to last.pt for export.")
    else:
        raise FileNotFoundError(
            "Training finished, but neither best.pt nor last.pt was found.\n"
            f"Checked:\n  {best_pt}\n  {last_pt}"
        )

    export_onnx(chosen_weights, args.imgsz, args.opset, args.half)


if __name__ == "__main__":
    main()
