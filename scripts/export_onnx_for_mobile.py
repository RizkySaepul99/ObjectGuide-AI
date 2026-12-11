#!/usr/bin/env python3
"""Ekspor model fine-tuned YOLOv8n (models/detection/best.pt) ke ONNX ringan untuk inferensi 100% di HP (PWA)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BEST_PT = PROJECT_ROOT / "models" / "detection" / "best.pt"
CLASSES_YAML = PROJECT_ROOT / "configs" / "classes.yaml"
KB_JSON = PROJECT_ROOT / "configs" / "knowledge_base.json"
PWA_MODELS_DIR = PROJECT_ROOT / "mobile_pwa" / "models"


def main() -> int:
    parser = argparse.ArgumentParser(description="Ekspor YOLOv8n best.pt ke ONNX untuk Mobile Live PWA.")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help="Resolusi input ONNX (default: 320 agar kencang di HP Android; bisa 640 untuk akurasi lebih tinggi).",
    )
    parser.add_argument(
        "--weights",
        default=str(BEST_PT),
        help="Path bobot YOLOv8n (.pt). Default: models/detection/best.pt",
    )
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"[ERROR] Bobot model tidak ditemukan di: {weights_path}")
        return 1

    from ultralytics import YOLO

    print(f"[EXPORT] Memuat {weights_path} dan mengekspor ke ONNX (imgsz={args.imgsz}, opset=12)...")
    model = YOLO(str(weights_path))
    exported_path_str = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=12,
        simplify=False,
        dynamic=False,
    )
    exported_path = Path(exported_path_str)
    if not exported_path.exists():
        print("[ERROR] File ONNX gagal dibuat.")
        return 1

    PWA_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_onnx = PWA_MODELS_DIR / "best.onnx"
    shutil.copy2(exported_path, target_onnx)

    # Tulis metadata model agar app.js otomatis tahu imgsz & daftar kelas
    classes_cfg = yaml.safe_load(CLASSES_YAML.read_text(encoding="utf-8"))
    kb_data = json.loads(KB_JSON.read_text(encoding="utf-8"))
    meta = {
        "model_file": "models/best.onnx",
        "imgsz": int(args.imgsz),
        "classes": classes_cfg["classes"],
        "knowledge_base": kb_data,
    }
    meta_path = PWA_MODELS_DIR / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    size_mb = target_onnx.stat().st_size / (1024**2)
    print(f"[DONE] Model ONNX tersimpan di : {target_onnx.resolve()} ({size_mb:.2f} MB)")
    print(f"[DONE] Metadata tersimpan di   : {meta_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
