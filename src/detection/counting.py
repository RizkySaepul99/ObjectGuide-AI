"""Modul penghitungan objek total & per kelas dalam bahasa Indonesia siap TTS."""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.detection.detector import DetectedObject


def _join_id_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} dan {items[1]}"
    return ", ".join(items[:-1]) + f", dan {items[-1]}"


def count_detections(objects: list[DetectedObject]) -> dict[str, Any]:
    """Hitung jumlah total objek, rincian per kelas kanonik, dan rincian nama Indonesia."""
    per_class = Counter(obj.class_name for obj in objects)
    per_class_id = Counter(obj.name_id for obj in objects)
    return {
        "total": len(objects),
        "per_class": dict(per_class),
        "per_class_id": dict(per_class_id),
    }


def format_count_sentence(
    objects: list[DetectedObject],
    target_class: str | None = None,
    target_name_id: str | None = None,
) -> str:
    """Format hasil penghitungan menjadi kalimat bahasa Indonesia yang natural untuk TTS."""
    if target_class is not None:
        matched = [o for o in objects if o.class_name == target_class]
        label = target_name_id or (matched[0].name_id if matched else target_class)
        if not matched:
            return f"Saya tidak menemukan {label} di depan Anda."
        return f"Saya mendeteksi {len(matched)} {label} di depan Anda."

    summary = count_detections(objects)
    total = summary["total"]
    if total == 0:
        return "Tidak ada objek yang terdeteksi di depan Anda."

    parts = [f"{qty} {nama}" for nama, qty in summary["per_class_id"].items()]
    detail = _join_id_list(parts)
    return f"Total ada {total} objek di depan Anda, yaitu {detail}."
