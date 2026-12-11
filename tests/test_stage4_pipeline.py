"""Unit test Gerbang Kelulusan Tahap 4 — Integrasi Pipeline End-to-End, UI Final, & Notebook."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np

from src.detection.detector import DetectedObject, DetectionResult
from src.pipeline import ObjectGuidePipeline
from src.speech.mms_tts import TTSResult, waveform_to_wav_bytes
from src.speech.whisper_asr import TranscriptionResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _MockDetector:
    weights_path = Path("models/detection/best.pt")
    device = "cuda:0"

    def detect(self, image, conf_threshold=None, render_annotated=True):
        objs = [
            DetectedObject(0, "bottle", "botol", 0.88, (40, 120, 130, 350), 640, 480),
            DetectedObject(3, "laptop", "laptop", 0.94, (200, 110, 460, 390), 640, 480),
        ]
        return DetectionResult(
            objects=objs,
            inference_ms=4.1,
            model_name="best.pt",
            device="cuda:0",
            annotated_rgb=np.zeros((480, 640, 3), dtype=np.uint8),
        )


class _MockASR:
    model_size = "small"
    device = "cpu"
    compute_type = "int8"

    def __init__(self, text: str) -> None:
        self._text = text

    def transcribe(self, audio_input, suffix=".wav"):
        return TranscriptionResult(text=self._text, language="id", latency_s=1.2, duration_s=2.0)


class _MockTTS:
    model_id = "facebook/mms-tts-ind"
    device = "cpu"

    def synthesize(self, text: str) -> TTSResult:
        wav = waveform_to_wav_bytes(np.zeros(1600, dtype=np.float32), 16000)
        return TTSResult(wav_bytes=wav, sample_rate=16000, duration_s=0.1, latency_s=0.5, text=text)


def test_pipeline_1tap_and_disambiguation_flow() -> None:
    pipe = ObjectGuidePipeline(
        detector=_MockDetector(),
        asr=_MockASR("Apa fungsi benda itu?"),
        tts=_MockTTS(),
    )

    # 1. Mode 1-Tap
    r1 = pipe.analyze_image_1tap(np.zeros((480, 640, 3), dtype=np.uint8), speak=True)
    assert r1.mode == "one_tap"
    assert len(r1.detections) == 2
    assert "botol" in r1.response_text.lower() and "laptop" in r1.response_text.lower()
    assert r1.wav_bytes is not None and len(r1.wav_bytes) > 44
    assert r1.active_object_class == "laptop"  # primary object

    # 2. Mode Tanya Suara dengan kata tunjuk "itu" -> merujuk ke laptop secara eksplisit
    r2 = pipe.answer_voice_query(b"RIFFdummy", detections=r1.detections, speak=True)
    assert r2.mode == "voice_query"
    assert r2.intent_result is not None
    assert r2.intent_result.intent == "object_function"
    assert r2.intent_result.target_class == "laptop"
    assert "laptop" in r2.response_text.lower()
    assert "asr_s" in r2.latencies and "tts_s" in r2.latencies

    # 3. Mode Tanya Teks: count_objects & find_object
    r3 = pipe.answer_text_query("Berapa jumlah botol?", detections=r1.detections, speak=False)
    assert "1 botol" in r3.response_text.lower()

    r4 = pipe.answer_text_query("Dimana botol saya?", detections=r1.detections, speak=False)
    assert "sebelah kiri" in r4.response_text.lower()


def test_stage4_files_syntax_and_notebook_valid() -> None:
    for rel in (
        "src/pipeline.py",
        "app/main.py",
        "scripts/benchmark_system.py",
        "scripts/build_submission_zip.py",
        "scripts/evaluate_voice_samples.py",
    ):
        p = PROJECT_ROOT / rel
        assert p.exists(), f"{rel} tidak ditemukan"
        py_compile.compile(str(p), doraise=True)

    nb_path = PROJECT_ROOT / "notebooks" / "ObjectGuide_AI_Model_dan_Evaluasi.ipynb"
    assert nb_path.exists(), "Notebook .ipynb pengumpulan dosen tidak ditemukan"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    note_path = PROJECT_ROOT / "CATATAN_UNTUK_DOSEN.txt"
    assert note_path.exists() and len(note_path.read_text(encoding="utf-8").strip()) > 100
