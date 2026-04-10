# ONNX Mobile Stack — GC10 Defect Detector

End-to-end pipeline for detecting steel surface defects:

- Train a YOLO model on GC10-DET on PC (GPU)
- Export to ONNX
- Run inference on Android via ONNX Runtime

## Dataset

GC10-DET: 10 classes of steel surface defects (`crease`, `crescent_gap`, `inclusion`, `oil_spot`, `punching_hole`, `rolled_pit`, `silk_spot`, `waist_folding`, `water_spot`, `welding_line`).

## Folder layout

```
pc/         train, export, and local ONNX verification scripts
android/    Android inference app
```

## Pipeline

```
GC10-DET dataset
      ↓  pc/convert_gc10_to_yolo.py
YOLO format dataset  (gc10_yolo/)
      ↓  pc/train_export.py
runs/gc10_defects/weights/best.onnx
      ↓  copy to android/app/src/main/assets/model.onnx
Android app
```

## Quick start

1. Download and convert the dataset — see `pc/README.md`
2. Train and export: `python pc/train_export.py`
3. Verify ONNX locally: `python pc/verify_onnx.py runs/gc10_defects/weights/best.onnx <image>`
4. Copy `best.onnx` → `android/app/src/main/assets/model.onnx`
5. Open `android/` in Android Studio, build, and run

## Known limitations

- Gallery image only — no live camera
- No quantization
- No NNAPI session options
