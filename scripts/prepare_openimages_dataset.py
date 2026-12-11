#!/usr/bin/env python3
"""Tahap 2: Unduh subset resmi Open Images V6 (10 kelas) via FiftyOne, split 70/15/15, dan ekspor format YOLO."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASSES_YAML = PROJECT_ROOT / "configs" / "classes.yaml"
OUTPUT_DATASET_DIR = PROJECT_ROOT / "data" / "processed" / "openimages_yolo"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"


def load_class_mappings() -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    cfg = yaml.safe_load(CLASSES_YAML.read_text(encoding="utf-8"))
    classes = cfg["classes"]
    oi_to_yolo_id: dict[str, int] = {}
    oi_labels: list[str] = []
    for c in classes:
        cid = int(c["id"])
        for oi_label in c["open_images_labels"]:
            oi_to_yolo_id[oi_label] = cid
            oi_labels.append(oi_label)
    return classes, oi_to_yolo_id, oi_labels


def extract_yolo_lines(sample: Any, oi_to_yolo_id: dict[str, int]) -> list[tuple[int, str]]:
    """Konversi deteksi FiftyOne Open Images menjadi baris format YOLO (class cx cy w h)."""
    det_field = None
    for candidate in ("ground_truth", "detections"):
        if sample.has_field(candidate) and getattr(sample, candidate) is not None:
            det_field = getattr(sample, candidate)
            break
    if det_field is None or not getattr(det_field, "detections", None):
        return []

    lines: list[tuple[int, str]] = []
    for det in det_field.detections:
        label = det.label
        if label not in oi_to_yolo_id:
            continue
        cid = oi_to_yolo_id[label]
        x, y, w, h = det.bounding_box  # FiftyOne: [top-left-x, top-left-y, width, height] normalized 0..1
        cx = max(0.0, min(1.0, x + w / 2.0))
        cy = max(0.0, min(1.0, y + h / 2.0))
        bw = max(0.0, min(1.0, w))
        bh = max(0.0, min(1.0, h))
        if bw <= 0.001 or bh <= 0.001:
            continue
        lines.append((cid, f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"))
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Unduh & siapkan subset Open Images V6 format YOLO.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1800,
        help="Jumlah maksimum gambar yang diunduh dari Open Images V6 (default: 1800).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed pengacakan untuk split 70/15/15.",
    )
    parser.add_argument(
        "--split-source",
        default="validation",
        choices=["validation", "train", "test"],
        help="Split sumber Open Images V6 yang diunduh (default: validation karena cepat & bersih).",
    )
    args = parser.parse_args()

    import fiftyone as fo
    import fiftyone.zoo as foz

    classes, oi_to_yolo_id, oi_labels = load_class_mappings()
    print(f"[INFO] Mengunduh Open Images V6 ({args.split_source}) maks {args.max_samples} sampel...")
    print(f"[INFO] Label Open Images ({len(oi_labels)}): {oi_labels}")

    dataset_name = f"objectguide_oi_{args.split_source}_{args.max_samples}"
    if fo.dataset_exists(dataset_name):
        fo.delete_dataset(dataset_name)

    dataset = foz.load_zoo_dataset(
        "open-images-v6",
        split=args.split_source,
        label_types=["detections"],
        classes=oi_labels,
        max_samples=args.max_samples,
        seed=args.seed,
        shuffle=True,
        dataset_name=dataset_name,
    )

    valid_records: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    for sample in dataset:
        img_path = Path(sample.filepath)
        if not img_path.exists():
            continue
        stem = img_path.stem
        if stem in seen_stems:
            continue
        yolo_lines = extract_yolo_lines(sample, oi_to_yolo_id)
        if not yolo_lines:
            continue
        seen_stems.add(stem)
        valid_records.append(
            {
                "stem": stem,
                "filepath": img_path,
                "lines": yolo_lines,
            }
        )

    if not valid_records:
        print("[ERROR] Tidak ada sampel berlabel valid yang ditemukan.")
        return 1

    rng = random.Random(args.seed)
    rng.shuffle(valid_records)
    n_total = len(valid_records)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.15)

    split_map = {
        "train": valid_records[:n_train],
        "val": valid_records[n_train : n_train + n_val],
        "test": valid_records[n_train + n_val :],
    }

    if OUTPUT_DATASET_DIR.exists():
        shutil.rmtree(OUTPUT_DATASET_DIR)
    for split_name in ("train", "val", "test"):
        (OUTPUT_DATASET_DIR / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DATASET_DIR / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    licenses_rows: list[dict[str, str]] = []
    class_split_counts: dict[tuple[str, int], int] = Counter()

    for split_name, records in split_map.items():
        for rec in records:
            src_img: Path = rec["filepath"]
            dst_img = OUTPUT_DATASET_DIR / "images" / split_name / src_img.name
            dst_lbl = OUTPUT_DATASET_DIR / "labels" / split_name / f"{rec['stem']}.txt"

            shutil.copy2(src_img, dst_img)
            dst_lbl.write_text("\n".join(line for _, line in rec["lines"]) + "\n", encoding="utf-8")

            for cid, _ in rec["lines"]:
                class_split_counts[(split_name, cid)] += 1

            licenses_rows.append(
                {
                    "image_id": rec["stem"],
                    "filename": src_img.name,
                    "split": split_name,
                    "dataset": "Open Images V6",
                    "image_license": "CC BY 2.0 (Open Images V6)",
                    "annotation_license": "CC BY 4.0",
                    "source_url": f"https://storage.googleapis.com/openimages/web/factsfigures_v6.html#{rec['stem']}",
                }
            )

    # Tulis dataset.yaml
    dataset_yaml_data = {
        "path": str(OUTPUT_DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": {int(c["id"]): str(c["name"]) for c in classes},
    }
    dataset_yaml_path = OUTPUT_DATASET_DIR / "dataset.yaml"
    dataset_yaml_path.write_text(yaml.safe_dump(dataset_yaml_data, sort_keys=False), encoding="utf-8")

    # Tulis data/metadata/licenses.csv
    licenses_csv = METADATA_DIR / "licenses.csv"
    with licenses_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "filename",
                "split",
                "dataset",
                "image_license",
                "annotation_license",
                "source_url",
            ],
        )
        writer.writeheader()
        writer.writerows(licenses_rows)

    # Tulis data/metadata/dataset_sources.csv
    sources_csv = METADATA_DIR / "dataset_sources.csv"
    with sources_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_id",
                "class_name",
                "open_images_labels",
                "train_boxes",
                "val_boxes",
                "test_boxes",
                "total_boxes",
            ],
        )
        writer.writeheader()
        for c in classes:
            cid = int(c["id"])
            tr = class_split_counts[("train", cid)]
            va = class_split_counts[("val", cid)]
            te = class_split_counts[("test", cid)]
            writer.writerow(
                {
                    "class_id": cid,
                    "class_name": c["name"],
                    "open_images_labels": ";".join(c["open_images_labels"]),
                    "train_boxes": tr,
                    "val_boxes": va,
                    "test_boxes": te,
                    "total_boxes": tr + va + te,
                }
            )

    print(f"[DONE] Dataset YOLO tersimpan di: {OUTPUT_DATASET_DIR.resolve()}")
    print(
        f"[DONE] Total gambar valid: {n_total} "
        f"(train={len(split_map['train'])}, val={len(split_map['val'])}, test={len(split_map['test'])})"
    )
    print(f"[DONE] Metadata tersimpan di: {licenses_csv} dan {sources_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
