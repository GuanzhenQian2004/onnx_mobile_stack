# Android — GC10 Defect Detector

Android app that runs GC10 defect detection using ONNX Runtime.

## What it does

- User picks an image from the gallery
- Image is preprocessed with letterbox resize to 640×640
- ONNX Runtime runs inference on-device
- Bounding boxes and defect class labels are drawn on the result image
- Inference time is shown in the UI

## Expected model

Place your exported ONNX model at:

```
android/app/src/main/assets/model.onnx
```

The app expects ONNX output shape `[1, N, 6]` where each row is:

```
x1  y1  x2  y2  score  class_id
```

Coordinates are absolute pixels in the 640×640 letterboxed space. This matches the default Ultralytics YOLO export format.

## Assets required

| File | Description |
|------|-------------|
| `app/src/main/assets/model.onnx` | Exported ONNX model |
| `app/src/main/assets/gc10_labels.txt` | One class name per line (already included) |

## Build

1. Open the `android/` folder in Android Studio
2. Let Gradle sync complete
3. Connect a device (minSdk 26 / Android 8.0)
4. Build and run

## Layout requirements

The activity layout must contain:

| View ID | Type | Purpose |
|---------|------|---------|
| `pickImageButton` | Button | Opens image picker |
| `imageView` | ImageView | Shows annotated result |
| `runtimeText` | TextView | Shows inference time |
| `resultText` | TextView | Shows detection list |

## Detection threshold

Confidence threshold is set at `0.25` in `MainActivity.kt`. Adjust `confThreshold` to change it.
