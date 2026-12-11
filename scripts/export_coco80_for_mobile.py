#!/usr/bin/env python3
"""Ekspor yolov8n.pt (Pretrained COCO 80 kelas) ke ONNX untuk Live PWA HP (bebas bias 'buku', jangkauan lebih baik)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_JSON = PROJECT_ROOT / "configs" / "knowledge_base.json"
PWA_MODELS_DIR = PROJECT_ROOT / "mobile_pwa" / "models"

# Pemetaan lengkap 80 kelas COCO ke Bahasa Indonesia alami
COCO80_ID = [
    ("person", "orang"),
    ("bicycle", "sepeda"),
    ("car", "mobil"),
    ("motorcycle", "sepeda motor"),
    ("airplane", "pesawat"),
    ("bus", "bus"),
    ("train", "kereta"),
    ("truck", "truk"),
    ("boat", "perahu"),
    ("traffic light", "lampu lalu lintas"),
    ("fire hydrant", "hidran"),
    ("stop sign", "rambu berhenti"),
    ("parking meter", "meteran parkir"),
    ("bench", "bangku"),
    ("bird", "burung"),
    ("cat", "kucing"),
    ("dog", "anjing"),
    ("horse", "kuda"),
    ("sheep", "domba"),
    ("cow", "sapi"),
    ("elephant", "gajah"),
    ("bear", "beruang"),
    ("zebra", "zebra"),
    ("giraffe", "jerapah"),
    ("backpack", "tas ransel"),
    ("umbrella", "payung"),
    ("handbag", "tas tangan"),
    ("tie", "dasi"),
    ("suitcase", "koper"),
    ("frisbee", "frisbee"),
    ("skis", "ski"),
    ("snowboard", "papan salju"),
    ("sports ball", "bola"),
    ("kite", "layang-layang"),
    ("baseball bat", "tongkat bisbol"),
    ("baseball glove", "sarung tangan"),
    ("skateboard", "papan seluncur"),
    ("surfboard", "papan selancar"),
    ("tennis racket", "raket tenis"),
    ("bottle", "botol"),
    ("wine glass", "gelas kaca"),
    ("cup", "gelas"),
    ("fork", "garpu"),
    ("knife", "pisau"),
    ("spoon", "sendok"),
    ("bowl", "mangkuk"),
    ("banana", "pisang"),
    ("apple", "apel"),
    ("sandwich", "roti lapis"),
    ("orange", "jeruk"),
    ("broccoli", "brokoli"),
    ("carrot", "wortel"),
    ("hot dog", "hot dog"),
    ("pizza", "pizza"),
    ("donut", "donat"),
    ("cake", "kue"),
    ("chair", "kursi"),
    ("couch", "sofa"),
    ("potted plant", "tanaman pot"),
    ("bed", "tempat tidur"),
    ("dining table", "meja"),
    ("toilet", "toilet"),
    ("tv", "televisi"),
    ("laptop", "laptop"),
    ("mouse", "mouse"),
    ("remote", "remot"),
    ("keyboard", "keyboard"),
    ("cell phone", "ponsel"),
    ("microwave", "microwave"),
    ("oven", "oven"),
    ("toaster", "pemanggang roti"),
    ("sink", "wastafel"),
    ("refrigerator", "kulkas"),
    ("book", "buku"),
    ("clock", "jam"),
    ("vase", "vas"),
    ("scissors", "gunting"),
    ("teddy bear", "boneka beruang"),
    ("hair drier", "pengering rambut"),
    ("toothbrush", "sikat gigi"),
]

# Alias nama COCO -> key knowledge_base.json
KB_ALIAS = {
    "cell phone": "mobile_phone",
    "remote": "remote_control",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Ekspor yolov8n.pt COCO 80 kelas ke ONNX untuk Live PWA HP.")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="Resolusi input ONNX (default: 416 — jauh lebih tajam untuk jarak menengah dibanding 320).",
    )
    args = parser.parse_args()

    from ultralytics import YOLO

    weights_path = PROJECT_ROOT / "yolov8n.pt"
    weights_arg = str(weights_path) if weights_path.exists() else "yolov8n.pt"

    print(f"[EXPORT] Memuat {weights_arg} (COCO 80 kelas) dan mengekspor ke ONNX (imgsz={args.imgsz})...")
    model = YOLO(weights_arg)
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=12,
            simplify=False,
            dynamic=False,
        )
    )

    PWA_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_onnx = PWA_MODELS_DIR / "best.onnx"
    shutil.copy2(exported_path, target_onnx)

    kb_base = json.loads(KB_JSON.read_text(encoding="utf-8")) if KB_JSON.exists() else {}
    kb_full = dict(kb_base)

    classes_list = []
    for idx, (en_name, id_name) in enumerate(COCO80_ID):
        kb_key = KB_ALIAS.get(en_name, en_name)
        if kb_key in kb_base and en_name not in kb_full:
            kb_full[en_name] = kb_base[kb_key]
        elif en_name not in kb_full:
            kb_full[en_name] = {
                "nama_id": id_name,
                "deskripsi": f"Benda {id_name} yang terdeteksi di sekitar Anda.",
                "fungsi": f"Merupakan objek {id_name} di lingkungan sekitar Anda.",
                "tips_aman": f"Berhati-hatilah saat melangkah atau meraih di sekitar {id_name}.",
            }
        classes_list.append(
            {
                "id": idx,
                "name": en_name,
                "name_id": id_name,
                "synonyms_id": [id_name, en_name],
            }
        )

    meta = {
        "model_file": "models/best.onnx",
        "model_label": "YOLOv8n COCO-80",
        "imgsz": int(args.imgsz),
        "classes": classes_list,
        "knowledge_base": kb_full,
    }
    meta_path = PWA_MODELS_DIR / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    size_mb = target_onnx.stat().st_size / (1024**2)
    print(f"[DONE] Model COCO-80 ONNX tersimpan di : {target_onnx.resolve()} ({size_mb:.2f} MB)")
    print(f"[DONE] Metadata 80 kelas tersimpan di  : {meta_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
