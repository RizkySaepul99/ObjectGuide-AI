#!/usr/bin/env python3
"""Tahap 4: Benchmark aktual end-to-end ObjectGuide AI & generasi sampel output (gambar + audio WAV)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psutil
import torch
from PIL import Image

from src.pipeline import ObjectGuidePipeline

TEST_IMG_DIR = PROJECT_ROOT / "data" / "processed" / "openimages_yolo" / "images" / "test"
OUT_SAMPLE_DIR = PROJECT_ROOT / "experiments" / "outputs"
BENCH_MD = PROJECT_ROOT / "experiments" / "benchmark_report.md"
BENCH_JSON = PROJECT_ROOT / "experiments" / "benchmark_report.json"

SAMPLE_VOICE_COMMANDS = [
    "Ada apa di depan saya?",
    "Berapa jumlah objek di depan?",
    "Apa fungsi benda itu?",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark aktual end-to-end ObjectGuide AI.")
    parser.add_argument("--num-images", type=int, default=5, help="Jumlah sampel gambar test yang diuji.")
    args = parser.parse_args()

    OUT_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    test_images = sorted(TEST_IMG_DIR.glob("*.jpg"))[: args.num_images]
    if not test_images:
        print(f"[ERROR] Tidak ada gambar test di {TEST_IMG_DIR}")
        return 1

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("[BENCH] Memuat ObjectGuidePipeline (YOLOv8n GPU + Whisper-small CPU + MMS-TTS CPU)...")
    pipeline = ObjectGuidePipeline(lazy_load=False)

    det_latencies_ms: list[float] = []
    tts_latencies_s: list[float] = []
    asr_latencies_s: list[float] = []
    e2e_1tap_s: list[float] = []
    e2e_voice_s: list[float] = []
    sample_records: list[dict[str, Any]] = []

    print(f"[BENCH] Menjalankan Mode 1-Tap pada {len(test_images)} gambar held-out test set...")
    last_dets = []
    for idx, img_path in enumerate(test_images, start=1):
        resp = pipeline.analyze_image_1tap(img_path, speak=True)
        last_dets = resp.detections
        det_latencies_ms.append(resp.latencies["detection_ms"])
        tts_latencies_s.append(resp.latencies["tts_s"])
        e2e_1tap_s.append(resp.latencies["total_s"])

        # Simpan sampel visual & audio hasil nyata untuk folder output pengumpulan dosen
        det_img_out = OUT_SAMPLE_DIR / f"sample_det_{idx}_{img_path.stem}.jpg"
        if resp.annotated_rgb is not None:
            Image.fromarray(resp.annotated_rgb).save(det_img_out, quality=90)

        wav_out = OUT_SAMPLE_DIR / f"sample_tts_1tap_{idx}.wav"
        if resp.wav_bytes:
            wav_out.write_bytes(resp.wav_bytes)

        sample_records.append(
            {
                "image": img_path.name,
                "num_detected": len(resp.detections),
                "classes": [d.name_id for d in resp.detections],
                "response_text": resp.response_text,
                "detection_ms": resp.latencies["detection_ms"],
                "tts_s": resp.latencies["tts_s"],
                "total_1tap_s": resp.latencies["total_s"],
                "saved_image": det_img_out.name,
                "saved_audio": wav_out.name,
            }
        )
        print(f"  [{idx}/{len(test_images)}] {img_path.name} -> {len(resp.detections)} objek | det={resp.latencies['detection_ms']} ms | tts={resp.latencies['tts_s']} s")

    print("[BENCH] Menjalankan uji loopback Tanya Suara (MMS-TTS -> Whisper-small ASR -> Intent -> MMS-TTS)...")
    voice_records: list[dict[str, Any]] = []
    for idx, cmd in enumerate(SAMPLE_VOICE_COMMANDS, start=1):
        cmd_wav = pipeline.tts.synthesize(cmd).wav_bytes
        v_resp = pipeline.answer_voice_query(cmd_wav, detections=last_dets, audio_suffix=".wav", speak=True)
        asr_latencies_s.append(v_resp.latencies.get("asr_s", 0.0))
        tts_latencies_s.append(v_resp.latencies.get("tts_s", 0.0))
        e2e_voice_s.append(v_resp.latencies.get("total_s", 0.0))

        ans_wav = OUT_SAMPLE_DIR / f"sample_voice_answer_{idx}.wav"
        if v_resp.wav_bytes:
            ans_wav.write_bytes(v_resp.wav_bytes)

        voice_records.append(
            {
                "spoken_command": cmd,
                "asr_transcript": v_resp.transcript,
                "predicted_intent": v_resp.intent_result.intent if v_resp.intent_result else None,
                "response_text": v_resp.response_text,
                "asr_s": v_resp.latencies.get("asr_s"),
                "tts_s": v_resp.latencies.get("tts_s"),
                "total_voice_s": v_resp.latencies.get("total_s"),
                "saved_audio": ans_wav.name,
            }
        )
        print(f"  [VOICE {idx}] '{cmd}' -> ASR: '{v_resp.transcript}' | intent={voice_records[-1]['predicted_intent']} | total={v_resp.latencies.get('total_s')} s")

    ram_gb = round(psutil.Process().memory_info().rss / (1024**3), 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_detection": pipeline.detector.weights_path.name,
        "device_detection": pipeline.detector.device,
        "device_asr": f"{pipeline.asr.device} ({pipeline.asr.compute_type})",
        "device_tts": pipeline.tts.device,
        "summary_metrics": {
            "avg_detection_ms": round(statistics.mean(det_latencies_ms), 2),
            "avg_asr_s": round(statistics.mean(asr_latencies_s), 3),
            "avg_tts_s": round(statistics.mean(tts_latencies_s), 3),
            "avg_e2e_1tap_s": round(statistics.mean(e2e_1tap_s), 3),
            "avg_e2e_voice_s": round(statistics.mean(e2e_voice_s), 3),
            "process_ram_gb": ram_gb,
            "peak_gpu_vram_mb": peak_vram_mb,
        },
        "one_tap_samples": sample_records,
        "voice_samples": voice_records,
    }

    BENCH_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    m = report["summary_metrics"]
    md = [
        "# Laporan Benchmark Aktual End-to-End — ObjectGuide AI",
        "",
        f"- **Waktu Pengukuran:** `{report['timestamp']}`",
        f"- **Model Deteksi:** `{report['model_detection']}` (`{report['device_detection']}`)",
        f"- **ASR / TTS:** Whisper-small (`{report['device_asr']}`) / MMS-TTS (`{report['device_tts']}`)",
        "",
        "## Ringkasan Metrik Performa Aktual",
        "",
        "| Metrik | Nilai Aktual |",
        "| :--- | :---: |",
        f"| Rata-rata Latensi Deteksi YOLOv8n | {m['avg_detection_ms']} ms |",
        f"| Rata-rata Latensi ASR Whisper-small (CPU int8) | {m['avg_asr_s']} s |",
        f"| Rata-rata Latensi TTS MMS-TTS (CPU) | {m['avg_tts_s']} s |",
        f"| Rata-rata Total Respons Mode 1-Tap (Deteksi + TTS) | {m['avg_e2e_1tap_s']} s |",
        f"| Rata-rata Total Respons Mode Tanya Suara (ASR + Intent + TTS) | {m['avg_e2e_voice_s']} s |",
        f"| Penggunaan RAM Proses | {m['process_ram_gb']} GB |",
        f"| Puncak VRAM GPU | {m['peak_gpu_vram_mb']} MB |",
        "",
        "## Sampel Output Tersimpan",
        f"- Folder sampel gambar deteksi & audio WAV: `{OUT_SAMPLE_DIR}`",
        "",
    ]
    BENCH_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[DONE] Benchmark tersimpan di: {BENCH_MD.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
