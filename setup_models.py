from __future__ import annotations

import importlib
from pathlib import Path


def export_yolov8_face_onnx() -> None:
    from ultralytics import YOLO

    preferred_face_weights = Path("yolov8n-face.pt")
    weights_name = "yolov8n-face.pt" if preferred_face_weights.exists() else "yolov8n.pt"
    if weights_name != "yolov8n-face.pt":
        print("yolov8n-face.pt not found. Falling back to yolov8n.pt (auto-download).")

    model = YOLO(weights_name)
    export_result = model.export(format="onnx")

    source = Path(str(export_result)) if export_result is not None else Path(weights_name).with_suffix(".onnx")
    target_dir = Path("models")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "yolov8n-face.onnx"

    if source.exists():
        if target.exists():
            target.unlink()
        source.replace(target)
        print(f"Saved: {target}")
    else:
        print(f"ONNX export file not found: {source}")


def warmup_easyocr() -> None:
    easyocr = importlib.import_module("easyocr")
    try:
        reader = easyocr.Reader(["en"], gpu=False)
        _ = reader
        print("EasyOCR models downloaded to the default cache folder (CPU mode).")
    except Exception as exc:
        print(f"EasyOCR warmup skipped due to error: {exc}")


def main() -> None:
    print("Step 1/2: Exporting YOLOv8 face model to ONNX...")
    export_yolov8_face_onnx()

    print("Step 2/2: Triggering EasyOCR model download...")
    warmup_easyocr()

    print("Done. Manually place Real-ESRGAN binaries in models/ as documented in SETUP.md")


if __name__ == "__main__":
    main()
