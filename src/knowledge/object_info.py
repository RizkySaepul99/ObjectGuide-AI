"""Pembaca knowledge_base.json & pencocokan sinonim/fuzzy untuk 10 kelas target."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from rapidfuzz import fuzz, process

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CLASSES_YAML = PROJECT_ROOT / "configs" / "classes.yaml"
DEFAULT_KB_JSON = PROJECT_ROOT / "configs" / "knowledge_base.json"


class ObjectKnowledgeBase:
    """Pencarian informasi deskripsi, fungsi, dan tips aman objek bagi tunanetra."""

    def __init__(
        self,
        classes_yaml: Path | str = DEFAULT_CLASSES_YAML,
        kb_json: Path | str = DEFAULT_KB_JSON,
    ) -> None:
        classes_data = yaml.safe_load(Path(classes_yaml).read_text(encoding="utf-8"))
        self.kb: dict[str, dict[str, str]] = json.loads(
            Path(kb_json).read_text(encoding="utf-8")
        )
        self.synonym_to_class: dict[str, str] = {}
        self.class_to_name_id: dict[str, str] = {}

        for entry in classes_data["classes"]:
            cname = str(entry["name"]).strip().lower()
            name_id = str(entry["name_id"]).strip().lower()
            self.class_to_name_id[cname] = name_id
            self.synonym_to_class[cname] = cname
            self.synonym_to_class[cname.replace("_", " ")] = cname
            self.synonym_to_class[name_id] = cname
            for syn in entry.get("synonyms_id", []):
                s = str(syn).strip().lower()
                if s:
                    self.synonym_to_class[s] = cname

    def resolve_class_name(self, query: str, fuzzy_threshold: int = 78) -> str | None:
        """Petakan kata/frasa objek (ID/EN/typo ASR) ke nama kelas kanonik."""
        cleaned = query.strip().lower()
        if not cleaned:
            return None
        if cleaned in self.synonym_to_class:
            return self.synonym_to_class[cleaned]

        # Cek kecocokan substring sinonim terpanjang lebih dulu
        for syn in sorted(self.synonym_to_class.keys(), key=len, reverse=True):
            if len(syn) >= 3 and syn in cleaned:
                return self.synonym_to_class[syn]

        match = process.extractOne(
            cleaned,
            list(self.synonym_to_class.keys()),
            scorer=fuzz.WRatio,
        )
        if match is not None and match[1] >= fuzzy_threshold:
            return self.synonym_to_class[match[0]]
        return None

    def get_name_id(self, class_name: str) -> str:
        return self.class_to_name_id.get(class_name, class_name)

    def get_info(self, class_or_query: str) -> dict[str, Any] | None:
        """Ambil detail knowledge base untuk nama kelas atau kueri sinonim."""
        cname = self.resolve_class_name(class_or_query)
        if cname is None or cname not in self.kb:
            return None
        entry = dict(self.kb[cname])
        entry["class_name"] = cname
        return entry

    def format_function_response(self, class_or_query: str, include_tip: bool = True) -> str:
        """Format penjelasan fungsi objek menjadi kalimat bahasa Indonesia siap TTS."""
        info = self.get_info(class_or_query)
        if info is None:
            return "Maaf, informasi mengenai fungsi objek tersebut belum tersedia."
        nama = info["nama_id"].capitalize()
        response = f"{nama} adalah {info['deskripsi'][0].lower() + info['deskripsi'][1:]} {info['fungsi']}"
        if include_tip and info.get("tips_aman"):
            response += f" Tips aman: {info['tips_aman']}"
        return response
