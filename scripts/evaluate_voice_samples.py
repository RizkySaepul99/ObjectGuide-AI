#!/usr/bin/env python3
"""Tahap 3: Evaluasi akurasi Intent Router & WER (Word Error Rate) perintah suara Bahasa Indonesia."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.detector import DetectedObject
from src.intent.intent_router import IntentRouter

DEFAULT_COMMAND_SUITE = [
    ("Ada apa di depan saya?", "describe_scene", None),
    ("Tolong jelaskan benda apa saja yang terlihat", "describe_scene", None),
    ("Deskripsikan ruangan di sekitar saya", "describe_scene", None),
    ("Ada berapa objek di depan?", "count_objects", None),
    ("Hitung jumlah botol di depan saya", "count_objects", "bottle"),
    ("Berapa banyak kursi yang terdeteksi?", "count_objects", "chair"),
    ("Dimana botol saya?", "find_object", "bottle"),
    ("Di mana letak ponselnya?", "find_object", "mobile_phone"),
    ("Cari tas ransel di sebelah mana", "find_object", "backpack"),
    ("Posisi laptop ada di mana?", "find_object", "laptop"),
    ("Cari remot tv dong", "find_object", "remote_control"),
    ("Apa fungsi botol?", "object_function", "bottle"),
    ("Kegunaan gelas untuk apa?", "object_function", "cup"),
    ("Benda itu buat apa?", "object_function", "laptop"),
    ("Apa fungsi benda tersebut?", "object_function", "laptop"),
    ("Dimana payungnya?", "find_object", "umbrella"),
]


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = reference.lower().strip().split()
    hyp_words = hypothesis.lower().strip().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    dp = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(len(ref_words) + 1):
        dp[i][0] = i
    for j in range(len(hyp_words) + 1):
        dp[0][j] = j
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[len(ref_words)][len(hyp_words)] / float(len(ref_words))


def _dummy_scene() -> list[DetectedObject]:
    return [
        DetectedObject(3, "laptop", "laptop", 0.92, (200, 120, 460, 380), 640, 480),
        DetectedObject(0, "bottle", "botol", 0.85, (40, 120, 120, 340), 640, 480),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluasi Intent Router & WER ASR Bahasa Indonesia.")
    parser.add_argument("--audio-manifest", default=None)
    parser.add_argument("--output", default="experiments/voice_intent_eval.json")
    args = parser.parse_args()

    router = IntentRouter()
    detections = _dummy_scene()
    records: list[dict[str, Any]] = []

    if args.audio_manifest:
        from src.speech.whisper_asr import WhisperASR

        asr = WhisperASR()
        with Path(args.audio_manifest).open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                asr_res = asr.transcribe(Path(row["audio_path"]))
                wer = compute_wer(row["reference_text"], asr_res.text)
                ir = router.route(asr_res.text, detections=detections)
                exp_cls = row.get("expected_class") or None
                ok = (ir.intent == row["expected_intent"]) and (ir.target_class == exp_cls)
                records.append(
                    {
                        "audio_path": row["audio_path"],
                        "reference": row["reference_text"],
                        "hypothesis": asr_res.text,
                        "wer": round(wer, 4),
                        "asr_latency_s": asr_res.latency_s,
                        "expected_intent": row["expected_intent"],
                        "predicted_intent": ir.intent,
                        "expected_class": exp_cls,
                        "predicted_class": ir.target_class,
                        "success": ok,
                    }
                )
    else:
        for text, exp_intent, exp_class in DEFAULT_COMMAND_SUITE:
            ir = router.route(text, detections=detections)
            ok = (ir.intent == exp_intent) and (ir.target_class == exp_class)
            records.append(
                {
                    "text": text,
                    "expected_intent": exp_intent,
                    "predicted_intent": ir.intent,
                    "expected_class": exp_class,
                    "predicted_class": ir.target_class,
                    "disambiguated": ir.resolved_via_disambiguation,
                    "success": ok,
                }
            )

    success_count = sum(1 for r in records if r["success"])
    success_rate = round((success_count / len(records)) * 100.0, 2) if records else 0.0
    avg_wer = (
        round(sum(r["wer"] for r in records) / len(records), 4)
        if records and "wer" in records[0]
        else None
    )

    summary = {
        "total_samples": len(records),
        "command_success_count": success_count,
        "command_success_rate_pct": success_rate,
        "average_wer": avg_wer,
        "details": records,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[EVAL] Command Recognition Success Rate: {success_count}/{len(records)} ({success_rate}%)")
    if avg_wer is not None:
        print(f"[EVAL] Average WER: {avg_wer:.4f}")
    print(f"[DONE] Laporan tersimpan di: {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
