"""Analisis posisi spasial relatif 2D (kiri/tengah/kanan) & pemilihan objek utama."""

from __future__ import annotations

from collections import defaultdict

from src.detection.detector import DetectedObject

LEFT_MAX_DEFAULT = 1.0 / 3.0
RIGHT_MIN_DEFAULT = 2.0 / 3.0


def classify_horizontal_position(
    center_x_ratio: float,
    left_max: float = LEFT_MAX_DEFAULT,
    right_min: float = RIGHT_MIN_DEFAULT,
) -> str:
    """Klasifikasikan posisi horizontal relatif 2D: kiri, tengah, atau kanan (tanpa klaim jarak fisik)."""
    if center_x_ratio < left_max:
        return "kiri"
    if center_x_ratio <= right_min:
        return "tengah"
    return "kanan"


def position_phrase(pos: str) -> str:
    """Ubah label posisi ke frasa bahasa Indonesia yang alami untuk TTS."""
    if pos == "kiri":
        return "di sebelah kiri"
    if pos == "kanan":
        return "di sebelah kanan"
    return "di tengah"


def select_primary_object(objects: list[DetectedObject]) -> DetectedObject | None:
    """Pilih satu objek utama (paling besar & paling dekat tengah) untuk disambiguasi kata 'itu'."""
    if not objects:
        return None

    def score(obj: DetectedObject) -> float:
        centrality = 1.0 - min(1.0, abs(obj.center_x_ratio - 0.5) * 2.0)
        return (obj.area_ratio * 2.0) + (centrality * 0.6) + (obj.confidence * 0.4)

    return max(objects, key=score)


def _join_id(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} dan {items[1]}"
    return ", ".join(items[:-1]) + f", dan {items[-1]}"


def describe_scene(
    objects: list[DetectedObject],
    left_max: float = LEFT_MAX_DEFAULT,
    right_min: float = RIGHT_MIN_DEFAULT,
) -> str:
    """Bangun deskripsi ringkas objek & posisi relatif 2D (kiri/tengah/kanan) siap dibacakan TTS."""
    if not objects:
        return (
            "Tidak ada objek target yang terdeteksi di depan Anda. "
            "Coba geser kamera perlahan atau ambil gambar lebih dekat."
        )

    grouped: dict[tuple[str, str], int] = defaultdict(int)
    for obj in objects:
        pos = classify_horizontal_position(obj.center_x_ratio, left_max, right_min)
        grouped[(obj.name_id, pos)] += 1

    # Urutkan dari kiri -> tengah -> kanan
    pos_order = {"kiri": 0, "tengah": 1, "kanan": 2}
    ordered_items = sorted(grouped.items(), key=lambda kv: (pos_order[kv[0][1]], kv[0][0]))

    phrases = [
        f"{qty} {nama_id} {position_phrase(pos)}"
        for (nama_id, pos), qty in ordered_items
    ]
    return f"Di depan Anda terdeteksi {len(objects)} objek, yaitu {_join_id(phrases)}."


def find_object_response(
    objects: list[DetectedObject],
    target_class: str,
    target_name_id: str,
    left_max: float = LEFT_MAX_DEFAULT,
    right_min: float = RIGHT_MIN_DEFAULT,
) -> str:
    """Bangun jawaban pencarian posisi objek tertentu dalam bahasa Indonesia."""
    matched = [o for o in objects if o.class_name == target_class]
    if not matched:
        return f"Maaf, saya tidak menemukan {target_name_id} di depan Anda."

    pos_counts: dict[str, int] = defaultdict(int)
    for obj in matched:
        pos = classify_horizontal_position(obj.center_x_ratio, left_max, right_min)
        pos_counts[pos] += 1

    pos_order = {"kiri": 0, "tengah": 1, "kanan": 2}
    ordered = sorted(pos_counts.items(), key=lambda kv: pos_order[kv[0]])

    if len(matched) == 1:
        pos = ordered[0][0]
        return f"Saya menemukan 1 {target_name_id} {position_phrase(pos)}."

    parts = [f"{qty} {position_phrase(pos)}" for pos, qty in ordered]
    return f"Saya menemukan {len(matched)} {target_name_id}, berada {_join_id(parts)}."
