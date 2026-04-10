# PC side: train and export

Scripts for converting the GC10-DET dataset, training YOLO, exporting to ONNX, and verifying the model locally.

## Dataset

Download GC10-DET from Kaggle:

```bash
pip install kaggle
kaggle datasets download -d alex000kim/gc10det
unzip gc10det.zip -d GC10-DET
```

Or download manually from: https://www.kaggle.com/datasets/alex000kim/gc10det

The extracted folder should contain:
```
GC10-DET/
    images/     raw images
    ann/        Supervisely JSON annotations
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> `requirements.txt` includes `onnxruntime-gpu`. PyTorch with CUDA support must be
> installed separately — follow the official instructions at https://pytorch.org/get-started/locally/
> and select the CUDA version matching your driver.

## Check GPU availability

Before training, verify that PyTorch can see your GPU:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Expected output example:
```
True
NVIDIA GeForce RTX 3060
```

If `False`, your PyTorch installation does not have CUDA support. Reinstall with the correct CUDA wheel.

## Convert dataset

```bash
python convert_gc10_to_yolo.py \
    --images-dir GC10-DET/img \
    --ann-dir GC10-DET/ann \
    --out-dir gc10_yolo
```

This creates `gc10_yolo/` with `images/train`, `images/val`, `labels/train`, `labels/val`, and `data.yaml`.

## Train and export

```bash
python train_export.py --device 0 --epochs 50 --imgsz 640
```

Outputs are written to `runs/gc10_defects/`. The exported ONNX file is printed at the end.

Common options:

| Flag | Default | Description |
|------|---------|-------------|
| `--data` | `gc10_yolo/data.yaml` | Dataset config |
| `--device` | `0` | GPU index (`0`, `1`, …) or `cpu` |
| `--epochs` | `50` | Training epochs |
| `--batch` | `16` | Batch size |
| `--imgsz` | `640` | Input image size |
| `--project` | `runs` | Output root directory |
| `--name` | `gc10_defects` | Run subfolder name |
| `--export-only` | off | Skip training, export from existing `.pt` |
| `--weights` | — | Path to `.pt` when using `--export-only` |
| `--opset` | `12` | ONNX opset version |
| `--half` | off | Export FP16 ONNX |

## Verify ONNX locally

```bash
python verify_onnx.py runs/gc10_defects/weights/best.onnx <image_path>
```

With ground truth comparison:

```bash
python verify_onnx.py runs/gc10_defects/weights/best.onnx <image_path> --ann-dir GC10-DET/ann
```

The script auto-selects CUDA if available, falls back to CPU otherwise.

Results are saved to `verify_outputs/`.

## Move model into Android

```bash
cp runs/gc10_defects/weights/best.onnx ../android/app/src/main/assets/model.onnx
```
