"""Unit test Gerbang Kelulusan Tahap 2 — Modul Visi, Counting, Spasial, & Knowledge Base."""

from __future__ import annotations

import py_compile
from pathlib import Path

from src.detection.counting import count_detections, format_count_sentence
from src.detection.detector import DetectedObject, ObjectDetector
from src.knowledge.object_info import ObjectKnowledgeBase
from src.spatial.spatial_analysis import (
    classify_horizontal_position,
    describe_scene,
    find_object_response,
    select_primary_object,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sample_objects() -> list[DetectedObject]:
    return [
        DetectedObject(
            class_id=0,
            class_name="bottle",
            name_id="botol",
            confidence=0.88,
            bbox_xyxy=(40.0, 100.0, 140.0, 360.0),  # center_x = 90/640 = 0.14 (kiri)
            image_width=640,
            image_height=480,
        ),
        DetectedObject(
            class_id=3,
            class_name="laptop",
            name_id="laptop",
            confidence=0.92,
            bbox_xyxy=(200.0, 120.0, 460.0, 380.0),  # center_x = 330/640 = 0.51 (tengah, area besar)
            image_width=640,
            image_height=480,
        ),
        DetectedObject(
            class_id=0,
            class_name="bottle",
            name_id="botol",
            confidence=0.79,
            bbox_xyxy=(500.0, 140.0, 580.0, 340.0),  # center_x = 540/640 = 0.84 (kanan)
            image_width=640,
            image_height=480,
        ),
    ]


def test_counting_totals_and_sentences() -> None:
    objs = _sample_objects()
    summary = count_detections(objs)
    assert summary["total"] == 3
    assert summary["per_class"] == {"bottle": 2, "laptop": 1}
    assert summary["per_class_id"] == {"botol": 2, "laptop": 1}

    all_txt = format_count_sentence(objs)
    assert "Total ada 3 objek" in all_txt
    assert "2 botol" in all_txt and "1 laptop" in all_txt

    target_txt = format_count_sentence(objs, target_class="bottle", target_name_id="botol")
    assert "2 botol" in target_txt

    missing_txt = format_count_sentence(objs, target_class="chair", target_name_id="kursi")
    assert "tidak menemukan kursi" in missing_txt.lower()

    empty_txt = format_count_sentence([])
    assert "tidak ada objek" in empty_txt.lower()


def test_spatial_classification_and_primary_object() -> None:
    assert classify_horizontal_position(0.10) == "kiri"
    assert classify_horizontal_position(0.50) == "tengah"
    assert classify_horizontal_position(0.85) == "kanan"

    objs = _sample_objects()
    primary = select_primary_object(objs)
    assert primary is not None
    assert primary.class_name == "laptop"

    scene_txt = describe_scene(objs)
    assert "3 objek" in scene_txt
    assert "di sebelah kiri" in scene_txt
    assert "di tengah" in scene_txt
    assert "di sebelah kanan" in scene_txt

    find_bottle = find_object_response(objs, "bottle", "botol")
    assert "2 botol" in find_bottle
    assert "kiri" in find_bottle and "kanan" in find_bottle

    find_missing = find_object_response(objs, "umbrella", "payung")
    assert "tidak menemukan payung" in find_missing.lower()


def test_knowledge_base_lookup_synonyms_and_fuzzy() -> None:
    kb = ObjectKnowledgeBase()
    assert kb.resolve_class_name("botol minum") == "bottle"
    assert kb.resolve_class_name("hp") == "mobile_phone"
    assert kb.resolve_class_name("cangkir kopi") == "cup"
    assert kb.resolve_class_name("remot tv") == "remote_control"
    # Typo ringan dari ASR
    assert kb.resolve_class_name("ransell") == "backpack"

    resp = kb.format_function_response("gelas")
    assert "Gelas" in resp and "Tips aman:" in resp


def test_detector_lazy_config_and_coco_mapping() -> None:
    det = ObjectDetector(lazy_load=True)
    assert len(det.id_to_meta) == 10
    assert len(det.target_coco_ids) == 10
    if not det.is_finetuned:
        mapped = det.map_raw_class_id(39)  # COCO bottle
        assert mapped is not None and mapped["name"] == "bottle"
        assert det.map_raw_class_id(999) is None


def test_stage2_scripts_syntax() -> None:
    for rel in ("scripts/prepare_openimages_dataset.py", "scripts/train_and_compare_yolo.py"):
        script_path = PROJECT_ROOT / rel
        assert script_path.exists(), f"{rel} tidak ditemukan"
        py_compile.compile(str(script_path), doraise=True)
