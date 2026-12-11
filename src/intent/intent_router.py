"""Intent Router berbasis aturan + RapidFuzz + disambiguasi kata tunjuk 'itu' (tanpa LLM)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from rapidfuzz import fuzz, process

from src.detection.detector import DetectedObject
from src.knowledge.object_info import ObjectKnowledgeBase
from src.spatial.spatial_analysis import select_primary_object

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_YAML = PROJECT_ROOT / "configs" / "model_config.yaml"

COUNT_KEYWORDS = (
    "berapa",
    "jumlah",
    "hitung",
    "total",
    "banyaknya",
)

FIND_KEYWORDS = (
    "di mana",
    "dimana",
    "letak",
    "posisi",
    "sebelah mana",
    "cari",
    "temukan",
    "ada di mana",
)

FUNCTION_KEYWORDS = (
    "fungsi",
    "kegunaan",
    "gunanya",
    "untuk apa",
    "buat apa",
    "dipakai untuk",
    "digunakan untuk",
    "manfaat",
    "jelaskan tentang",
    "apa itu",
)

DESCRIBE_KEYWORDS = (
    "ada apa",
    "apa saja",
    "apa aja",
    "di depan",
    "sekitar",
    "deskripsikan",
    "jelaskan",
    "lihat apa",
    "terlihat",
    "benda apa",
    "objek apa",
)

PRONOUN_CUES = ("itu", "tersebut", "tadi", "ini")

STOPWORDS = {
    "ada", "apa", "aja", "saja", "yang", "di", "ke", "dari", "depan", "saya",
    "aku", "kamu", "anda", "tolong", "coba", "dong", "ya", "nih", "sih",
    "berapa", "jumlah", "hitung", "total", "banyak", "banyaknya",
    "mana", "dimana", "letak", "posisi", "sebelah", "cari", "temukan",
    "fungsi", "kegunaan", "guna", "untuk", "buat", "dipakai", "digunakan",
    "manfaat", "tentang", "jelaskan", "deskripsikan", "lihat", "terlihat",
    "benda", "objek", "barang", "sekitar", "ruangan", "itu", "tersebut", "ini", "tadi",
}


@dataclass
class IntentResult:
    """Hasil klasifikasi intent & ekstraksi objek target."""

    intent: str  # describe_scene | count_objects | find_object | object_function
    target_class: str | None
    target_name_id: str | None
    normalized_text: str
    raw_text: str
    resolved_via_disambiguation: bool = False
    match_score: float = 100.0


def normalize_indonesian_text(text: str) -> str:
    """Normalisasi teks lisan bahasa Indonesia (huruf kecil, tanda baca, variasi 'dimana', akhiran '-nya')."""
    lowered = text.lower().strip()
    lowered = re.sub(r"[^\w\s]", " ", lowered)
    lowered = re.sub(r"\bdimana\b", "di mana", lowered)
    lowered = re.sub(r"\bapa aja\b", "apa saja", lowered)
    lowered = re.sub(r"\bhand\s*phone\b", "handphone", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()

    # Lepas akhiran -nya pada kata benda umum (mis. botolnya -> botol, fungsinya -> fungsi)
    tokens: list[str] = []
    for tok in lowered.split():
        if len(tok) > 5 and tok.endswith("nya") and tok not in ("banyaknya", "gunanya"):
            tokens.append(tok[:-3])
        else:
            tokens.append(tok)
    return " ".join(tokens)


class IntentRouter:
    """Router 4 intent wajib (describe_scene, count_objects, find_object, object_function) + disambiguasi 'itu'."""

    def __init__(
        self,
        kb: ObjectKnowledgeBase | None = None,
        model_yaml: Path | str = DEFAULT_MODEL_YAML,
        fuzzy_threshold: int | None = None,
    ) -> None:
        self.kb = kb or ObjectKnowledgeBase()
        if fuzzy_threshold is None:
            cfg = yaml.safe_load(Path(model_yaml).read_text(encoding="utf-8"))
            self.fuzzy_threshold = int(cfg.get("intent", {}).get("fuzzy_threshold", 78))
        else:
            self.fuzzy_threshold = int(fuzzy_threshold)

        self._synonyms_sorted = sorted(
            self.kb.synonym_to_class.keys(),
            key=len,
            reverse=True,
        )

    def extract_object_class(self, normalized_text: str) -> tuple[str | None, float]:
        """Ekstrak nama kelas target dari kalimat memakai kamus sinonim + RapidFuzz."""
        if not normalized_text:
            return None, 0.0

        # 1. Exact phrase / word boundary match pada sinonim terpanjang lebih dulu
        for syn in self._synonyms_sorted:
            if re.search(rf"\b{re.escape(syn)}\b", normalized_text):
                return self.kb.synonym_to_class[syn], 100.0

        # 2. Fuzzy match pada token non-stopword (menangani typo ASR seperti 'ransell', 'botoll')
        candidate_tokens = [
            tok for tok in normalized_text.split()
            if tok not in STOPWORDS and len(tok) >= 3
        ]
        # Tambahkan bigram kandidat untuk sinonim 2 kata (mis. 'tas ransel', 'remot tv')
        candidates = list(candidate_tokens)
        for i in range(len(candidate_tokens) - 1):
            candidates.append(f"{candidate_tokens[i]} {candidate_tokens[i + 1]}")

        best_class: str | None = None
        best_score = 0.0
        for cand in candidates:
            match = process.extractOne(
                cand,
                self._synonyms_sorted,
                scorer=fuzz.ratio,
            )
            if match is not None and match[1] >= self.fuzzy_threshold and match[1] > best_score:
                best_class = self.kb.synonym_to_class[match[0]]
                best_score = float(match[1])

        return best_class, round(best_score, 1)

    @staticmethod
    def _has_any(text: str, keywords: tuple[str, ...]) -> bool:
        return any(kw in text for kw in keywords)

    @staticmethod
    def _has_pronoun_cue(normalized_text: str) -> bool:
        tokens = set(normalized_text.split())
        return any(cue in tokens for cue in PRONOUN_CUES)

    def _classify_intent(self, normalized_text: str, has_target: bool) -> str:
        # Prioritas intent spesifik terlebih dahulu
        if self._has_any(normalized_text, FUNCTION_KEYWORDS):
            # Khusus "apa itu" tanpa konteks sekitar -> object_function
            return "object_function"
        if self._has_any(normalized_text, COUNT_KEYWORDS):
            return "count_objects"
        if self._has_any(normalized_text, FIND_KEYWORDS):
            return "find_object"
        if self._has_any(normalized_text, DESCRIBE_KEYWORDS):
            return "describe_scene"
        if has_target:
            return "find_object"
        return "describe_scene"

    def route(
        self,
        raw_text: str,
        detections: list[DetectedObject] | None = None,
        last_object_class: str | None = None,
    ) -> IntentResult:
        """Klasifikasikan perintah suara, ekstrak objek, dan lakukan disambiguasi 'itu' bila perlu."""
        normalized = normalize_indonesian_text(raw_text)
        target_class, match_score = self.extract_object_class(normalized)
        intent = self._classify_intent(normalized, has_target=target_class is not None)

        resolved_via_disambiguation = False
        needs_object = intent in ("object_function", "find_object") or (
            intent == "count_objects" and self._has_pronoun_cue(normalized)
        )

        if target_class is None and needs_object and (
            self._has_pronoun_cue(normalized) or intent == "object_function"
        ):
            if last_object_class:
                target_class = last_object_class
                resolved_via_disambiguation = True
                match_score = 100.0
            elif detections:
                primary = select_primary_object(detections)
                if primary is not None:
                    target_class = primary.class_name
                    resolved_via_disambiguation = True
                    match_score = 100.0

        target_name_id = self.kb.get_name_id(target_class) if target_class else None

        return IntentResult(
            intent=intent,
            target_class=target_class,
            target_name_id=target_name_id,
            normalized_text=normalized,
            raw_text=raw_text,
            resolved_via_disambiguation=resolved_via_disambiguation,
            match_score=match_score,
        )
