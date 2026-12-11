#!/usr/bin/env python3
"""Pengemas ZIP Pengumpulan Tugas Besar ML (Dataset + Notebook .ipynb + Model + Output + Catatan Notepad)."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def add_file_if_exists(zf: zipfile.ZipFile, src: Path, arcname: str) -> bool:
    if src.exists() and src.is_file():
        zf.write(src, arcname=arcname)
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Buat ZIP pengumpulan Tugas Besar ML sesuai ketentuan dosen (tanpa laprak)."
    )
    parser.add_argument(
        "--output",
        default="Pengumpulan_TugasBesar_ObjectGuide_AI.zip",
        help="Nama file ZIP output.",
    )
    parser.add_argument(
        "--include-all-images",
        action="store_true",
        help="Sertakan seluruh 1.008 gambar dataset Open Images V6 (ukuran ZIP akan lebih besar, ~150-300 MB). Default: sertakan sampel 30 gambar test + seluruh metadata & label.",
    )
    args = parser.parse_args()

    out_zip = PROJECT_ROOT / args.output
    if out_zip.exists():
        out_zip.unlink()

    added_count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Catatan Notepad untuk Dosen
        if add_file_if_exists(zf, PROJECT_ROOT / "CATATAN_UNTUK_DOSEN.txt", "CATATAN_UNTUK_DOSEN.txt"):
            added_count += 1

        # 2. Model (.ipynb + best.pt + kode src/configs)
        if add_file_if_exists(
            zf,
            PROJECT_ROOT / "notebooks" / "ObjectGuide_AI_Model_dan_Evaluasi.ipynb",
            "model/ObjectGuide_AI_Model_dan_Evaluasi.ipynb",
        ):
            added_count += 1
        if add_file_if_exists(zf, PROJECT_ROOT / "models" / "detection" / "best.pt", "model/best.pt"):
            added_count += 1
        for cfg_file in (PROJECT_ROOT / "configs").glob("*"):
            if cfg_file.is_file():
                zf.write(cfg_file, arcname=f"model/configs/{cfg_file.name}")
                added_count += 1
        for src_file in (PROJECT_ROOT / "src").rglob("*.py"):
            rel = src_file.relative_to(PROJECT_ROOT)
            zf.write(src_file, arcname=f"model/{rel.as_posix()}")
            added_count += 1
        if add_file_if_exists(zf, PROJECT_ROOT / "app" / "main.py", "model/app/main.py"):
            added_count += 1
        if add_file_if_exists(zf, PROJECT_ROOT / "requirements.txt", "model/requirements.txt"):
            added_count += 1

        # 3. Dataset (metadata, dataset.yaml, labels, dan gambar)
        oi_dir = PROJECT_ROOT / "data" / "processed" / "openimages_yolo"
        add_file_if_exists(zf, oi_dir / "dataset.yaml", "dataset/openimages_yolo/dataset.yaml")
        for meta_csv in (PROJECT_ROOT / "data" / "metadata").glob("*.csv"):
            zf.write(meta_csv, arcname=f"dataset/metadata/{meta_csv.name}")
            added_count += 1

        if args.include_all_images:
            for sub in ("images", "labels"):
                sub_dir = oi_dir / sub
                if sub_dir.exists():
                    for f in sub_dir.rglob("*"):
                        if f.is_file():
                            rel = f.relative_to(oi_dir)
                            zf.write(f, arcname=f"dataset/openimages_yolo/{rel.as_posix()}")
                            added_count += 1
        else:
            # Sertakan seluruh file label YOLO (ringan) + 30 gambar sampel test agar ZIP ringan & cepat diunggah
            lbl_dir = oi_dir / "labels"
            if lbl_dir.exists():
                for f in lbl_dir.rglob("*.txt"):
                    rel = f.relative_to(oi_dir)
                    zf.write(f, arcname=f"dataset/openimages_yolo/{rel.as_posix()}")
                    added_count += 1
            test_imgs = sorted((oi_dir / "images" / "test").glob("*.jpg"))[:30]
            for f in test_imgs:
                zf.write(f, arcname=f"dataset/openimages_yolo/images/test_sample/{f.name}")
                added_count += 1

        # 4. Output (hasil evaluasi, kurva training, sampel deteksi & audio WAV)
        for exp_file in [
            PROJECT_ROOT / "experiments" / "yolo_comparison.md",
            PROJECT_ROOT / "experiments" / "yolo_comparison.json",
            PROJECT_ROOT / "experiments" / "benchmark_report.md",
            PROJECT_ROOT / "experiments" / "benchmark_report.json",
            PROJECT_ROOT / "experiments" / "voice_intent_eval.json",
            PROJECT_ROOT / "docs" / "local_audit_report.md",
            PROJECT_ROOT / "docs" / "license_audit.md",
        ]:
            if add_file_if_exists(zf, exp_file, f"output/reports/{exp_file.name}"):
                added_count += 1

        train_run_dir = PROJECT_ROOT / "experiments" / "runs" / "train_yolov8n_objectguide"
        if train_run_dir.exists():
            for plot_file in train_run_dir.glob("*.png"):
                zf.write(plot_file, arcname=f"output/training_plots/{plot_file.name}")
                added_count += 1
            for plot_file in train_run_dir.glob("*.jpg"):
                zf.write(plot_file, arcname=f"output/training_plots/{plot_file.name}")
                added_count += 1
            if add_file_if_exists(zf, train_run_dir / "results.csv", "output/training_plots/results.csv"):
                added_count += 1

        sample_out_dir = PROJECT_ROOT / "experiments" / "outputs"
        if sample_out_dir.exists():
            for f in sample_out_dir.iterdir():
                if f.is_file():
                    zf.write(f, arcname=f"output/inference_samples/{f.name}")
                    added_count += 1

    size_mb = out_zip.stat().st_size / (1024**2)
    print(f"[DONE] ZIP pengumpulan dosen berhasil dibuat: {out_zip.resolve()}")
    print(f"[DONE] Total file dikemas: {added_count} | Ukuran: {size_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
