"""Unit test Gerbang Kelulusan Tahap 1 — Konfigurasi & Vertical Slice Mobile."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASSES_YAML = PROJECT_ROOT / "configs" / "classes.yaml"
MODEL_YAML = PROJECT_ROOT / "configs" / "model_config.yaml"
KB_JSON = PROJECT_ROOT / "configs" / "knowledge_base.json"
APP_MAIN = PROJECT_ROOT / "app" / "main.py"
RUN_SCRIPT = PROJECT_ROOT / "scripts" / "run_mobile_demo.ps1"


def test_classes_yaml_structure_and_mappings() -> None:
    assert CLASSES_YAML.exists(), "configs/classes.yaml tidak ditemukan"
    data = yaml.safe_load(CLASSES_YAML.read_text(encoding="utf-8"))
    assert data["num_classes"] == 10
    classes = data["classes"]
    assert len(classes) == 10

    ids = [c["id"] for c in classes]
    assert ids == list(range(10)), "ID kelas harus 0 sampai 9 berurutan"

    names = [c["name"] for c in classes]
    expected_names = [
        "bottle",
        "book",
        "chair",
        "laptop",
        "mobile_phone",
        "cup",
        "backpack",
        "clock",
        "umbrella",
        "remote_control",
    ]
    assert names == expected_names

    coco_ids = [c["coco_id"] for c in classes]
    assert len(set(coco_ids)) == 10, "COCO ID harus unik untuk 10 kelas"

    cup_entry = next(c for c in classes if c["name"] == "cup")
    assert set(cup_entry["open_images_labels"]) == {"Coffee cup", "Mug"}

    for c in classes:
        assert c["name_id"].strip(), f"name_id kosong untuk {c['name']}"
        assert len(c["synonyms_id"]) >= 2, f"Minimal 2 sinonim untuk {c['name']}"


def test_model_config_baseline_rules() -> None:
    assert MODEL_YAML.exists(), "configs/model_config.yaml tidak ditemukan"
    cfg = yaml.safe_load(MODEL_YAML.read_text(encoding="utf-8"))

    assert cfg["detection"]["device"] == "cuda"
    assert cfg["detection"]["conf_threshold"] == 0.25
    assert cfg["asr"]["model_size"] == "small"
    assert cfg["asr"]["language"] == "id"
    assert cfg["asr"]["device"] == "cpu"
    assert cfg["asr"]["compute_type"] == "int8"
    assert cfg["tts"]["model_id"] == "facebook/mms-tts-ind"
    assert cfg["tts"]["device"] == "cpu"


def test_knowledge_base_covers_all_10_classes() -> None:
    assert KB_JSON.exists(), "configs/knowledge_base.json tidak ditemukan"
    classes_data = yaml.safe_load(CLASSES_YAML.read_text(encoding="utf-8"))
    kb = json.loads(KB_JSON.read_text(encoding="utf-8"))

    class_names = {c["name"] for c in classes_data["classes"]}
    assert set(kb.keys()) == class_names

    for name in class_names:
        entry = kb[name]
        for field in ("nama_id", "deskripsi", "fungsi", "tips_aman"):
            assert field in entry and isinstance(entry[field], str) and len(entry[field].strip()) >= 2


def test_stage1_app_and_powershell_ascii() -> None:
    assert APP_MAIN.exists(), "app/main.py tidak ditemukan"
    py_compile.compile(str(APP_MAIN), doraise=True)

    assert RUN_SCRIPT.exists(), "scripts/run_mobile_demo.ps1 tidak ditemukan"
    raw_bytes = RUN_SCRIPT.read_bytes()
    raw_bytes.decode("ascii")
