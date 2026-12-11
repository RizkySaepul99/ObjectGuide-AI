#!/usr/bin/env python3
"""Tahap 2: Evaluasi A/B Baseline Pretrained YOLOv8n (COCO) vs Fine-Tuned YOLOv8n pada held-out test set."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASSES_YAML = PROJECT_ROOT / "configs" / "classes.yaml"
MODEL_YAML = PROJECT_ROOT / "configs" / "model_config.yaml"
DEFAULT_DATASET_YAML = PROJECT_ROOT / "data" / "processed" / "openimages_yolo" / "dataset.yaml"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
BEST_PT_TARGET = PROJECT_ROOT / "models" / "detection" / "best.pt"


def build_coco_eval_dataset(dataset_dir: Path, classes_cfg: dict[str, Any]) -> tuple[Path, list[int]]:
    """Bangun salinan label test terpetakan ke COCO ID agar Baseline COCO dievaluasi adil (apples-to-apples)."""
    coco_eval_dir = dataset_dir.parent / "_coco_baseline_test_eval"
    if coco_eval_dir.exists():
        shutil.rmtree(coco_eval_dir)

    img_test_dst = coco_eval_dir / "images" / "test"
    lbl_test_dst = coco_eval_dir / "labels" / "test"
    img_test_dst.mkdir(parents=True, exist_ok=True)
    lbl_test_dst.mkdir(parents=True, exist_ok=True)

    id_to_coco = {int(c["id"]): int(c["coco_id"]) for c in classes_cfg["classes"]}
    target_coco_ids = sorted(id_to_coco.values())

    src_img_dir = dataset_dir / "images" / "test"
    src_lbl_dir = dataset_dir / "labels" / "test"

    for img_file in src_img_dir.iterdir():
        if img_file.is_file():
            shutil.copy2(img_file, img_test_dst / img_file.name)

    for lbl_file in src_lbl_dir.glob("*.txt"):
        remapped_lines: list[str] = []
        for raw_line in lbl_file.read_text(encoding="utf-8").splitlines():
            parts = raw_line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            if cid in id_to_coco:
                remapped_lines.append(" ".join([str(id_to_coco[cid])] + parts[1:]))
        (lbl_test_dst / lbl_file.name).write_text(
            "\n".join(remapped_lines) + ("\n" if remapped_lines else ""),
            encoding="utf-8",
        )

    # Nama kelas lengkap 0..79 agar valid untuk bobot COCO 80 kelas
    names_80 = {i: f"coco_{i}" for i in range(80)}
    for c in classes_cfg["classes"]:
        names_80[int(c["coco_id"])] = str(c["name"])

    coco_yaml = coco_eval_dir / "dataset_coco_eval.yaml"
    coco_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(coco_eval_dir.resolve()),
                "train": "images/test",
                "val": "images/test",
                "test": "images/test",
                "nc": 80,
                "names": names_80,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return coco_yaml, target_coco_ids


def extract_metrics(val_results: Any) -> dict[str, float]:
    box = val_results.box
    return {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Training & evaluasi A/B YOLOv8n ObjectGuide AI.")
    parser.add_argument("--train", action="store_true", help="Jalankan fine-tuning YOLOv8n sebelum evaluasi.")
    parser.add_argument("--epochs", type=int, default=50, help="Jumlah epoch training (default: 50).")
    parser.add_argument("--batch", type=int, default=16, help="Ukuran batch GPU RTX 5050 (default: 16).")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran gambar (default: 640).")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (default: 10).")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_YAML), help="Path ke dataset.yaml.")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    dataset_yaml = Path(args.dataset).resolve()
    if not dataset_yaml.exists():
        print(f"[ERROR] dataset.yaml tidak ditemukan di {dataset_yaml}.")
        print("Jalankan dulu: .\\.venv\\Scripts\\python.exe scripts\\prepare_openimages_dataset.py --max-samples 1800")
        return 1

    classes_cfg = yaml.safe_load(CLASSES_YAML.read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(MODEL_YAML.read_text(encoding="utf-8"))
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device evaluasi/training: {'cuda:0' if device == 0 else 'cpu'}")

    # 1. Evaluasi Baseline Pretrained YOLOv8n (COCO) pada held-out test set
    print("\n[STEP 1/3] Mengevaluasi Baseline Pretrained YOLOv8n (COCO) pada held-out test set...")
    coco_eval_yaml, target_coco_ids = build_coco_eval_dataset(dataset_yaml.parent, classes_cfg)
    baseline_model = YOLO(model_cfg["detection"]["base_weights"])
    baseline_val = baseline_model.val(
        data=str(coco_eval_yaml),
        split="test",
        classes=target_coco_ids,
        imgsz=args.imgsz,
        device=device,
        project=str(EXPERIMENTS_DIR / "runs"),
        name="eval_baseline_coco",
        exist_ok=True,
        verbose=False,
    )
    baseline_metrics = extract_metrics(baseline_val)
    print(f"[BASELINE COCO] {baseline_metrics}")

    # 2. Fine-tuning YOLOv8n (opsional via --train)
    finetuned_metrics: dict[str, float] | None = None
    if args.train:
        print(f"\n[STEP 2/3] Melatih Fine-Tuned YOLOv8n ({args.epochs} epochs, batch={args.batch}, amp=True)...")
        train_model = YOLO(model_cfg["detection"]["base_weights"])
        train_results = train_model.train(
            data=str(dataset_yaml),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            amp=True,
            patience=args.patience,
            seed=42,
            device=device,
            workers=4,
            project=str(EXPERIMENTS_DIR / "runs"),
            name="train_yolov8n_objectguide",
            exist_ok=True,
        )
        best_pt_src = Path(train_results.save_dir) / "weights" / "best.pt"
        if best_pt_src.exists():
            BEST_PT_TARGET.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_pt_src, BEST_PT_TARGET)
            print(f"[OK] Bobot terbaik disalin ke: {BEST_PT_TARGET}")

    # 3. Evaluasi Fine-Tuned YOLOv8n pada held-out test set yang sama
    if BEST_PT_TARGET.exists():
        print("\n[STEP 3/3] Mengevaluasi Fine-Tuned YOLOv8n (best.pt) pada held-out test set...")
        ft_model = YOLO(str(BEST_PT_TARGET))
        ft_val = ft_model.val(
            data=str(dataset_yaml),
            split="test",
            imgsz=args.imgsz,
            device=device,
            project=str(EXPERIMENTS_DIR / "runs"),
            name="eval_finetuned_yolo",
            exist_ok=True,
            verbose=False,
        )
        finetuned_metrics = extract_metrics(ft_val)
        print(f"[FINE-TUNED] {finetuned_metrics}")
    else:
        print("\n[WARN] models/detection/best.pt belum ada. Jalankan dengan --train untuk melatih.")

    # Tentukan rekomendasi objektif berbasis metrik aktual
    if finetuned_metrics is not None:
        if finetuned_metrics["map50_95"] >= baseline_metrics["map50_95"]:
            recommendation = (
                "Gunakan **Fine-Tuned YOLOv8n (`models/detection/best.pt`)** karena "
                "mAP50-95 pada held-out test set sama atau lebih tinggi dibanding Baseline COCO."
            )
        else:
            recommendation = (
                "Pertahankan **Baseline Pretrained YOLOv8n (`yolov8n.pt`)** untuk demo MVP "
                "karena mAP50-95 fine-tuned lebih rendah (indikasi overfitting/catastrophic forgetting). "
                "Catat hasil jujur ini pada analisis eksperimen."
            )
    else:
        recommendation = "Jalankan ulang skrip dengan flag `--train` untuk memperoleh hasil perbandingan lengkap."

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    report_json = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_yaml": str(dataset_yaml),
        "baseline_coco": baseline_metrics,
        "finetuned_yolov8n": finetuned_metrics,
        "recommendation": recommendation,
    }
    (EXPERIMENTS_DIR / "yolo_comparison.json").write_text(
        json.dumps(report_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md_lines = [
        "# Perbandingan A/B YOLOv8n — Baseline COCO vs. Fine-Tuned (Held-Out Test Set)",
        "",
        f"- **Waktu Evaluasi:** `{report_json['timestamp']}`",
        f"- **Dataset Test:** `{dataset_yaml}`",
        "",
        "| Model | Precision | Recall | mAP50 | mAP50-95 |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Baseline Pretrained YOLOv8n (COCO, 10 kelas target) | {baseline_metrics['precision']:.4f} | {baseline_metrics['recall']:.4f} | {baseline_metrics['map50']:.4f} | {baseline_metrics['map50_95']:.4f} |",
    ]
    if finetuned_metrics is not None:
        md_lines.append(
            f"| Fine-Tuned YOLOv8n (`models/detection/best.pt`) | {finetuned_metrics['precision']:.4f} | {finetuned_metrics['recall']:.4f} | {finetuned_metrics['map50']:.4f} | {finetuned_metrics['map50_95']:.4f} |"
        )
    else:
        md_lines.append("| Fine-Tuned YOLOv8n (`models/detection/best.pt`) | - | - | - | - |")

    md_lines.extend(["", "## Rekomendasi Objektif", "", recommendation, ""])
    md_path = EXPERIMENTS_DIR / "yolo_comparison.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n[DONE] Laporan perbandingan tersimpan di: {md_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
