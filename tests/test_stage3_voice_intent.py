"""Unit test Gerbang Kelulusan Tahap 3 — ASR, Intent Router + RapidFuzz + Disambiguasi 'itu', & MMS-TTS."""

from __future__ import annotations

import io
import py_compile
import wave
from pathlib import Path

import numpy as np

from src.detection.detector import DetectedObject
from src.intent.intent_router import IntentRouter, normalize_indonesian_text
from src.speech.mms_tts import MMSTTS, clean_text_for_tts, waveform_to_wav_bytes
from src.speech.whisper_asr import WhisperASR

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sample_detections() -> list[DetectedObject]:
    return [
        DetectedObject(0, "bottle", "botol", 0.85, (40, 120, 120, 340), 640, 480),
        DetectedObject(3, "laptop", "laptop", 0.93, (200, 110, 470, 390), 640, 480),  # primary
    ]


def test_indonesian_normalization() -> None:
    assert normalize_indonesian_text("Dimana botolnya?!") == "di mana botol"
    assert normalize_indonesian_text("Ada apa aja di depan?") == "ada apa saja di depan"


def test_four_required_intents() -> None:
    router = IntentRouter()
    dets = _sample_detections()

    r1 = router.route("Ada apa di depan saya?", detections=dets)
    assert r1.intent == "describe_scene"

    r2 = router.route("Berapa jumlah botol di depan?", detections=dets)
    assert r2.intent == "count_objects"
    assert r2.target_class == "bottle"

    r3 = router.route("Di mana ponsel saya?", detections=dets)
    assert r3.intent == "find_object"
    assert r3.target_class == "mobile_phone"

    r4 = router.route("Apa fungsi cangkir kopi?", detections=dets)
    assert r4.intent == "object_function"
    assert r4.target_class == "cup"


def test_fuzzy_asr_typo_matching() -> None:
    router = IntentRouter()
    r = router.route("Cari ransell saya dimana")
    assert r.intent == "find_object"
    assert r.target_class == "backpack"


def test_disambiguation_itu_with_session_and_primary_fallback() -> None:
    router = IntentRouter()
    dets = _sample_detections()

    # 1. Jika ada konteks objek terakhir di sesi -> pakai last_object_class
    r_session = router.route("Untuk apa benda itu?", detections=dets, last_object_class="bottle")
    assert r_session.intent == "object_function"
    assert r_session.target_class == "bottle"
    assert r_session.target_name_id == "botol"
    assert r_session.resolved_via_disambiguation is True

    # 2. Jika belum ada konteks sesi -> fallback ke objek utama (laptop)
    r_primary = router.route("Apa fungsi benda tersebut?", detections=dets, last_object_class=None)
    assert r_primary.intent == "object_function"
    assert r_primary.target_class == "laptop"
    assert r_primary.target_name_id == "laptop"
    assert r_primary.resolved_via_disambiguation is True


def test_speech_wrappers_lazy_config_and_wav_encoding() -> None:
    asr = WhisperASR(lazy_load=True)
    assert asr.model_size == "small"
    assert asr.device == "cpu"
    assert asr.compute_type == "int8"
    assert asr.language == "id"

    tts = MMSTTS(lazy_load=True)
    assert tts.model_id == "facebook/mms-tts-ind"
    assert tts.device == "cpu"

    assert clean_text_for_tts("**Halo**, ini `botol`!") == "Halo, ini botol!"

    dummy_wave = np.zeros(1600, dtype=np.float32)
    wav_bytes = waveform_to_wav_bytes(dummy_wave, 16000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600

    eval_script = PROJECT_ROOT / "scripts" / "evaluate_voice_samples.py"
    assert eval_script.exists()
    py_compile.compile(str(eval_script), doraise=True)
