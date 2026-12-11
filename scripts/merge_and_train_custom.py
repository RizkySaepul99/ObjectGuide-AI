#!/usr/bin/env python3
"""Gabungkan dataset Roboflow ZIP (data/raw/*.zip) + Open Images V6 secara seimbang, latih YOLOv8s di RTX 5050, dan ekspor ke Mobile Live PWA."""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OI_DATASET_DIR = PROJECT_ROOT / "data" / "processed" / "openimages_yolo"
MERGED_DIR = PROJECT_ROOT / "data" / "processed" / "merged_custom_yolo"
KB_JSON = PROJECT_ROOT / "configs" / "knowledge_base.json"
PWA_MODELS_DIR = PROJECT_ROOT / "mobile_pwa" / "models"
CUSTOM_PT_OUT = PROJECT_ROOT / "models" / "detection" / "best_custom_pwa.pt"

# Pemetaan nama kelas mentah (case-insensitive) -> (canonical_name, nama_id, tips_aman)
CANONICAL_MAP: dict[str, tuple[str, str, str]] = {
    "bottle": ("bottle", "botol", "Raba perlahan dari sisi samping agar botol tidak tersenggol jatuh."),
    "tumbler": ("bottle", "botol", "Raba perlahan dari sisi samping agar botol tidak tersenggol jatuh."),
    "book": ("book", "buku", "Angkat buku dengan kedua tangan jika tebal agar tidak meluncur."),
    "chair": ("chair", "kursi", "Perhatikan posisi kaki kursi di lantai agar tidak tersandung."),
    "laptop": ("laptop", "laptop", "Jauhkan cairan dari sekitar laptop dan waspadai kabel daya."),
    "mobile_phone": ("mobile_phone", "ponsel", "Letakkan ponsel jauh dari tepi meja agar tidak jatuh."),
    "cell_phone": ("mobile_phone", "ponsel", "Letakkan ponsel jauh dari tepi meja agar tidak jatuh."),
    "phone": ("mobile_phone", "ponsel", "Letakkan ponsel jauh dari tepi meja agar tidak jatuh."),
    "cup": ("cup", "gelas", "Dekatkan punggung jari pelan-pelan untuk mengecek apakah isinya panas."),
    "mug": ("cup", "gelas", "Dekatkan punggung jari pelan-pelan untuk mengecek apakah isinya panas."),
    "coffee_cup": ("cup", "gelas", "Dekatkan punggung jari pelan-pelan untuk mengecek apakah isinya panas."),
    "backpack": ("backpack", "tas ransel", "Simpan tas merapat ke dinding agar tali tas tidak tersangkut kaki."),
    "clock": ("clock", "jam", "Geser perlahan jika berupa jam meja agar tidak terjatuh."),
    "umbrella": ("umbrella", "payung", "Arahkan ujung payung ke bawah menjauh dari wajah saat membuka."),
    "remote_control": ("remote_control", "remot", "Simpan remot di tempat tetap agar mudah ditemukan kembali."),
    "remote": ("remote_control", "remot", "Simpan remot di tempat tetap agar mudah ditemukan kembali."),
    "kettle": ("kettle", "teko", "Hati-hati, teko listrik mungkin berisi air panas; pegang hanya bagian gagangnya."),
    "electric_kettle": ("kettle", "teko", "Hati-hati, teko listrik mungkin berisi air panas; pegang hanya bagian gagangnya."),
    "rice_cooker": ("rice_cooker", "magic com", "Hati-hati, bagian atas magic com bisa mengeluarkan uap panas saat memasak."),
    "ricecooker": ("rice_cooker", "magic com", "Hati-hati, bagian atas magic com bisa mengeluarkan uap panas saat memasak."),
    "magic_com": ("rice_cooker", "magic com", "Hati-hati, bagian atas magic com bisa mengeluarkan uap panas saat memasak."),
    "table": ("table", "meja", "Waspadai sudut dan tepi meja di depan Anda saat melangkah."),
    "dining_table": ("table", "meja", "Waspadai sudut dan tepi meja di depan Anda saat melangkah."),
    "door": ("door", "pintu", "Raba perlahan gagang pintu sebelum mendorong atau menarik."),
    "stairs": ("stairs", "tangga", "Hati-hati ada tangga di depan Anda, gunakan pegangan tangga jika tersedia."),
    "stair": ("stairs", "tangga", "Hati-hati ada tangga di depan Anda, gunakan pegangan tangga jika tersedia."),
    "windows": ("window", "jendela", "Perhatikan bingkai kaca jendela di sekitar Anda."),
    "window": ("window", "jendela", "Perhatikan bingkai kaca jendela di sekitar Anda."),
    "person": ("person", "orang", "Ada orang di depan Anda, sesuaikan langkah agar tidak bertabrakan."),
    "car": ("car", "mobil", "Waspada, ada mobil di sekitar Anda."),
    "motorcycle": ("motorcycle", "sepeda motor", "Waspada, ada sepeda motor di sekitar Anda."),
    "bus": ("bus", "bus", "Waspada, ada kendaraan bus di sekitar Anda."),
    "van": ("vehicle", "kendaraan", "Waspada, ada kendaraan besar di sekitar Anda."),
    "lorry": ("vehicle", "kendaraan", "Waspada, ada kendaraan besar di sekitar Anda."),
    "truck": ("vehicle", "kendaraan", "Waspada, ada kendaraan besar di sekitar Anda."),
}


def norm_label(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    return s


def map_to_canonical(raw_label: str) -> tuple[str, str, str]:
    key = norm_label(raw_label)
    if key in CANONICAL_MAP:
        return CANONICAL_MAP[key]
    clean = key or "objek"
    return (clean, clean.replace("_", " "), f"Berhati-hatilah saat melangkah di sekitar {clean.replace('_', ' ')}.")


def parse_yolo_yaml_names(yaml_path: Path) -> dict[int, str]:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data.get("names", {})
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def collect_pairs_from_root(root: Path, id_to_raw_name: dict[int, str]) -> dict[str, list[tuple[Path, Path, dict[int, str]]]]:
    """Kumpulkan pasangan (image_path, label_path, id_to_raw_name) per split train/val/test."""
    splits: dict[str, list[tuple[Path, Path, dict[int, str]]]] = {"train": [], "val": [], "test": []}

    split_aliases = {
        "train": ["train", "images/train"],
        "val": ["valid", "val", "images/val", "images/valid"],
        "test": ["test", "images/test"],
    }

    for split_key, candidates in split_aliases.items():
        for cand in candidates:
            cand_dir = root / cand
            if not cand_dir.exists():
                continue
            img_dir = cand_dir / "images" if (cand_dir / "images").exists() else cand_dir
            if cand.startswith("images/"):
                lbl_dir = root / cand.replace("images/", "labels/", 1)
            else:
                lbl_dir = cand_dir / "labels"
            if not img_dir.exists() or not lbl_dir.exists():
                continue

            for img_path in img_dir.iterdir():
                if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if lbl_path.exists():
                    splits[split_key].append((img_path, lbl_path, id_to_raw_name))
            if splits[split_key]:
                break

    return splits


def remap_label_file(
    lbl_path: Path,
    id_to_raw: dict[int, str],
    canonical_to_id: dict[str, int],
) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        try:
            old_id = int(float(parts[0]))
        except ValueError:
            continue
        raw_name = id_to_raw.get(old_id)
        if raw_name is None:
            continue
        cname, _, _ = map_to_canonical(raw_name)
        new_id = canonical_to_id[cname]
        # Pastikan hanya ambil 5 kolom detection (cx cy w h), abaikan polygon jika ada
        coords = parts[1:5]
        out.append((new_id, " ".join([str(new_id)] + coords)))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Gabungkan Roboflow ZIP + Open Images V6, latih YOLOv8s, dan ekspor ke PWA.")
    parser.add_argument("--base-model", default="yolov8s.pt", help="Model dasar (default: yolov8s.pt).")
    parser.add_argument("--epochs", type=int, default=30, help="Jumlah epoch training (default: 30).")
    parser.add_argument("--batch", type=int, default=16, help="Batch size GPU RTX 5050 (default: 16).")
    parser.add_argument("--imgsz", type=int, default=416, help="Ukuran gambar training & ONNX (default: 416).")
    parser.add_argument("--max-per-zip", type=int, default=800, help="Batas maks gambar per ZIP Roboflow agar seimbang (default: 800).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    zip_files = sorted(RAW_DIR.glob("*.zip"))
    if not zip_files:
        print(f"[ERROR] Tidak ada file .zip di {RAW_DIR}")
        return 1

    # Hindari duplikasi jika ada Blind Help.v1i dan Blind Help.v3i sekaligus -> ambil yang lebih besar (v1i)
    names_lower = {z.name.lower(): z for z in zip_files}
    if any("blind help.v1" in n for n in names_lower) and any("blind help.v3" in n for n in names_lower):
        zip_files = [z for z in zip_files if "blind help.v3" not in z.name.lower()]
        print("[INFO] Melewati Blind Help.v3i karena Blind Help.v1i (versi lebih lengkap) sudah ada.")

    print(f"[STEP 1/4] Membaca {len(zip_files)} ZIP Roboflow + Open Images V6...")

    with tempfile.TemporaryDirectory(prefix="og_merge_") as tmp_str:
        tmp_dir = Path(tmp_str)
        all_sources: list[tuple[str, dict[str, list[tuple[Path, Path, dict[int, str]]]], int]] = []
        discovered_canonicals: dict[str, tuple[str, str]] = {}  # cname -> (nama_id, tips)

        # 1. Sumber Open Images V6 yang sudah ada
        oi_yaml = OI_DATASET_DIR / "dataset.yaml"
        if oi_yaml.exists():
            oi_names = parse_yolo_yaml_names(oi_yaml)
            oi_splits = collect_pairs_from_root(OI_DATASET_DIR, oi_names)
            all_sources.append(("openimages", oi_splits, 1))
            for rn in oi_names.values():
                cn, nid, tip = map_to_canonical(rn)
                discovered_canonicals[cn] = (nid, tip)
            print(f"  + Open Images V6: train={len(oi_splits['train'])}, val={len(oi_splits['val'])}, test={len(oi_splits['test'])}")

        # 2. Sumber ZIP Roboflow di data/raw/
        for zidx, zpath in enumerate(zip_files):
            extract_dir = tmp_dir / f"zip_{zidx}"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(extract_dir)

            yaml_candidates = list(extract_dir.rglob("data.yaml"))
            if not yaml_candidates:
                print(f"  [WARN] data.yaml tidak ditemukan di {zpath.name}, dilewati.")
                continue
            ds_yaml = yaml_candidates[0]
            ds_root = ds_yaml.parent
            raw_names = parse_yolo_yaml_names(ds_yaml)
            splits = collect_pairs_from_root(ds_root, raw_names)

            # Cap agar dataset raksasa tidak mendominasi kelas kecil
            total_in_zip = sum(len(v) for v in splits.values())
            if total_in_zip > args.max_per_zip:
                ratio = args.max_per_zip / float(total_in_zip)
                for sk in ("train", "val", "test"):
                    rng.shuffle(splits[sk])
                    keep = max(1 if splits[sk] else 0, int(len(splits[sk]) * ratio))
                    splits[sk] = splits[sk][:keep]

            # Oversample 2x khusus di train jika dataset kecil (< 300 gambar, seperti Rice Cooker)
            oversample = 2 if total_in_zip < 300 else 1
            all_sources.append((f"rf{zidx}", splits, oversample))
            for rn in raw_names.values():
                cn, nid, tip = map_to_canonical(rn)
                discovered_canonicals[cn] = (nid, tip)
            print(
                f"  + {zpath.name}: train={len(splits['train'])} (x{oversample}), "
                f"val={len(splits['val'])}, test={len(splits['test'])} | kelas={list(raw_names.values())}"
            )

        # Tetapkan urutan ID kelas kanonik
        canonical_list = sorted(discovered_canonicals.keys())
        canonical_to_id = {cn: idx for idx, cn in enumerate(canonical_list)}

        if MERGED_DIR.exists():
            shutil.rmtree(MERGED_DIR)
        for sk in ("train", "val", "test"):
            (MERGED_DIR / "images" / sk).mkdir(parents=True, exist_ok=True)
            (MERGED_DIR / "labels" / sk).mkdir(parents=True, exist_ok=True)

        box_counts = Counter()
        img_counts = Counter()

        for prefix, splits, oversample in all_sources:
            for sk in ("train", "val", "test"):
                repeat_n = oversample if sk == "train" else 1
                for rep in range(repeat_n):
                    for idx, (img_p, lbl_p, id_to_raw) in enumerate(splits[sk]):
                        lines = remap_label_file(lbl_p, id_to_raw, canonical_to_id)
                        if not lines:
                            continue
                        stem = f"{prefix}_{sk}_r{rep}_{idx:05d}"
                        dst_img = MERGED_DIR / "images" / sk / f"{stem}{img_p.suffix.lower()}"
                        dst_lbl = MERGED_DIR / "labels" / sk / f"{stem}.txt"
                        shutil.copy2(img_p, dst_img)
                        dst_lbl.write_text("\n".join(l for _, l in lines) + "\n", encoding="utf-8")
                        img_counts[sk] += 1
                        for cid, _ in lines:
                            box_counts[cid] += 1

        merged_yaml = MERGED_DIR / "dataset.yaml"
        merged_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": str(MERGED_DIR.resolve()),
                    "train": "images/train",
                    "val": "images/val",
                    "test": "images/test",
                    "nc": len(canonical_list),
                    "names": {idx: cn for idx, cn in enumerate(canonical_list)},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    print(f"\n[MERGED] Total gambar: train={img_counts['train']}, val={img_counts['val']}, test={img_counts['test']}")
    print(f"[MERGED] Total kelas ({len(canonical_list)}):")
    for idx, cn in enumerate(canonical_list):
        nid, _ = discovered_canonicals[cn]
        print(f"  [{idx:2d}] {cn:16s} ({nid:14s}) -> {box_counts[idx]} kotak")

    # 3. Training di GPU RTX 5050
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"\n[STEP 2/4] Melatih {args.base_model} pada dataset gabungan ({args.epochs} epochs, imgsz={args.imgsz}, batch={args.batch})...")
    model = YOLO(args.base_model)
    results = model.train(
        data=str(merged_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        amp=True,
        patience=8,
        seed=args.seed,
        device=device,
        workers=4,
        project=str(PROJECT_ROOT / "experiments" / "runs"),
        name="train_custom_roboflow_pwa",
        exist_ok=True,
    )

    best_src = Path(results.save_dir) / "weights" / "best.pt"
    CUSTOM_PT_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, CUSTOM_PT_OUT)
    print(f"[OK] Bobot custom terbaik tersimpan di: {CUSTOM_PT_OUT}")

    # 4. Ekspor ke ONNX & perbarui mobile_pwa/models/
    print(f"\n[STEP 3/4] Mengekspor {CUSTOM_PT_OUT.name} ke ONNX (imgsz={args.imgsz}) untuk Live PWA HP...")
    export_model = YOLO(str(CUSTOM_PT_OUT))
    onnx_src = Path(
        export_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=12,
            simplify=False,
            dynamic=False,
        )
    )
    PWA_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_onnx = PWA_MODELS_DIR / "best.onnx"
    shutil.copy2(onnx_src, target_onnx)

    kb_base = json.loads(KB_JSON.read_text(encoding="utf-8")) if KB_JSON.exists() else {}
    kb_full = dict(kb_base)
    classes_meta = []
    for idx, cn in enumerate(canonical_list):
        nid, tip = discovered_canonicals[cn]
        if cn not in kb_full:
            kb_full[cn] = {
                "nama_id": nid,
                "deskripsi": f"Benda {nid} yang terdeteksi di sekitar Anda.",
                "fungsi": f"Merupakan objek {nid} di lingkungan sekitar Anda.",
                "tips_aman": tip,
            }
        classes_meta.append(
            {
                "id": idx,
                "name": cn,
                "name_id": nid,
                "synonyms_id": list({nid, cn, cn.replace("_", " ")}),
            }
        )

    meta = {
        "model_file": "models/best.onnx",
        "model_label": "YOLOv8s Custom (Teko + Magic Com + Indoor)",
        "imgsz": int(args.imgsz),
        "allowed_class_ids": list(range(len(canonical_list))),
        "classes": classes_meta,
        "knowledge_base": kb_full,
    }
    (PWA_MODELS_DIR / "model_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    size_mb = target_onnx.stat().st_size / (1024**2)
    print(f"\n[STEP 4/4] SELESAI! Model custom PWA tersimpan di: {target_onnx.resolve()} ({size_mb:.2f} MB)")
    print("[INFO] Refresh Tab Samaran di Chrome HP Android sekarang untuk langsung menguji deteksi Teko & Magic Com!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
