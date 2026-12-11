"""Orkestrator end-to-end ObjectGuide AI (terpisah dari UI Streamlit)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.detection.counting import format_count_sentence
from src.detection.detector import DetectedObject, DetectionResult, ObjectDetector
from src.intent.intent_router import IntentResult, IntentRouter
from src.knowledge.object_info import ObjectKnowledgeBase
from src.spatial.spatial_analysis import (
    describe_scene,
    find_object_response,
    select_primary_object,
)
from src.speech.mms_tts import MMSTTS
from src.speech.whisper_asr import WhisperASR


@dataclass
class PipelineResponse:
    """Hasil satu siklus interaksi ObjectGuide AI (1-Tap atau Tanya Suara)."""

    mode: str  # "one_tap" | "voice_query" | "text_query"
    response_text: str
    detections: list[DetectedObject]
    annotated_rgb: np.ndarray | None = None
    transcript: str | None = None
    intent_result: IntentResult | None = None
    wav_bytes: bytes | None = None
    audio_duration_s: float = 0.0
    latencies: dict[str, float] = field(default_factory=dict)
    active_object_class: str | None = None


class ObjectGuidePipeline:
    """Orkestrator utama: YOLOv8n (GPU) + Spatial/Counting + Whisper-small (CPU) + Intent + MMS-TTS (CPU)."""

    def __init__(
        self,
        detector: ObjectDetector | None = None,
        asr: WhisperASR | None = None,
        tts: MMSTTS | None = None,
        kb: ObjectKnowledgeBase | None = None,
        router: IntentRouter | None = None,
        lazy_load: bool = False,
    ) -> None:
        self.kb = kb or ObjectKnowledgeBase()
        self.router = router or IntentRouter(kb=self.kb)
        self.detector = detector or ObjectDetector(lazy_load=lazy_load)
        self.asr = asr or WhisperASR(lazy_load=lazy_load)
        self.tts = tts or MMSTTS(lazy_load=lazy_load)
        self.last_object_class: str | None = None

    def analyze_image_1tap(
        self,
        image: Image.Image | np.ndarray | str | Path,
        conf_threshold: float | None = None,
        speak: bool = True,
    ) -> PipelineResponse:
        """Mode Cepat 1-Tap: Deteksi gambar -> deskripsi posisi 2D -> sintesis suara MMS-TTS."""
        t_start = time.perf_counter()
        det_res: DetectionResult = self.detector.detect(
            image,
            conf_threshold=conf_threshold,
            render_annotated=True,
        )
        primary = select_primary_object(det_res.objects)
        if primary is not None:
            self.last_object_class = primary.class_name

        response_text = describe_scene(det_res.objects)
        wav_bytes = None
        audio_dur = 0.0
        tts_s = 0.0
        if speak:
            tts_res = self.tts.synthesize(response_text)
            wav_bytes = tts_res.wav_bytes
            audio_dur = tts_res.duration_s
            tts_s = tts_res.latency_s

        total_s = round(time.perf_counter() - t_start, 3)
        return PipelineResponse(
            mode="one_tap",
            response_text=response_text,
            detections=det_res.objects,
            annotated_rgb=det_res.annotated_rgb,
            wav_bytes=wav_bytes,
            audio_duration_s=audio_dur,
            latencies={
                "detection_ms": det_res.inference_ms,
                "tts_s": tts_s,
                "total_s": total_s,
            },
            active_object_class=self.last_object_class,
        )

    def _build_answer_for_intent(
        self,
        intent_res: IntentResult,
        detections: list[DetectedObject],
    ) -> str:
        intent = intent_res.intent
        target_cls = intent_res.target_class
        target_id = intent_res.target_name_id

        if intent == "describe_scene":
            return describe_scene(detections)

        if intent == "count_objects":
            return format_count_sentence(
                detections,
                target_class=target_cls,
                target_name_id=target_id,
            )

        if intent == "find_object":
            if target_cls and target_id:
                ans = find_object_response(detections, target_cls, target_id)
                if intent_res.resolved_via_disambiguation:
                    return f"Untuk {target_id}: {ans}"
                return ans
            return describe_scene(detections)

        if intent == "object_function":
            if target_cls:
                ans = self.kb.format_function_response(target_cls, include_tip=True)
                if intent_res.resolved_via_disambiguation and target_id:
                    return f"Maksud Anda {target_id}. {ans}"
                return ans
            return (
                "Maaf, saya belum menangkap nama objek yang Anda tanyakan. "
                "Silakan sebutkan nama bendanya, misalnya fungsi botol atau fungsi laptop."
            )

        return describe_scene(detections)

    def answer_text_query(
        self,
        query_text: str,
        detections: list[DetectedObject],
        speak: bool = True,
    ) -> PipelineResponse:
        """Jawab pertanyaan teks terhadap daftar deteksi aktif (juga dipakai setelah ASR)."""
        t_start = time.perf_counter()
        t_int = time.perf_counter()
        intent_res = self.router.route(
            query_text,
            detections=detections,
            last_object_class=self.last_object_class,
        )
        intent_ms = round((time.perf_counter() - t_int) * 1000.0, 2)

        if intent_res.target_class:
            self.last_object_class = intent_res.target_class

        response_text = self._build_answer_for_intent(intent_res, detections)
        wav_bytes = None
        audio_dur = 0.0
        tts_s = 0.0
        if speak:
            tts_res = self.tts.synthesize(response_text)
            wav_bytes = tts_res.wav_bytes
            audio_dur = tts_res.duration_s
            tts_s = tts_res.latency_s

        total_s = round(time.perf_counter() - t_start, 3)
        return PipelineResponse(
            mode="text_query",
            response_text=response_text,
            detections=detections,
            transcript=query_text,
            intent_result=intent_res,
            wav_bytes=wav_bytes,
            audio_duration_s=audio_dur,
            latencies={
                "intent_ms": intent_ms,
                "tts_s": tts_s,
                "total_s": total_s,
            },
            active_object_class=self.last_object_class,
        )

    def answer_voice_query(
        self,
        audio_input: str | Path | bytes | np.ndarray,
        detections: list[DetectedObject],
        audio_suffix: str = ".wav",
        speak: bool = True,
    ) -> PipelineResponse:
        """Mode Tanya Suara: Whisper-small ASR (CPU) -> Intent Router -> Jawaban Teks & Audio MMS-TTS."""
        t_start = time.perf_counter()
        asr_res = self.asr.transcribe(audio_input, suffix=audio_suffix)
        transcript = asr_res.text.strip()

        if not transcript:
            fallback_text = (
                "Maaf, suara Anda belum terdengar jelas. "
                "Silakan tekan rekam ulang dan ucapkan perintah lebih dekat ke mikrofon."
            )
            wav_bytes = None
            audio_dur = 0.0
            tts_s = 0.0
            if speak:
                tts_res = self.tts.synthesize(fallback_text)
                wav_bytes = tts_res.wav_bytes
                audio_dur = tts_res.duration_s
                tts_s = tts_res.latency_s
            return PipelineResponse(
                mode="voice_query",
                response_text=fallback_text,
                detections=detections,
                transcript="",
                wav_bytes=wav_bytes,
                audio_duration_s=audio_dur,
                latencies={
                    "asr_s": asr_res.latency_s,
                    "tts_s": tts_s,
                    "total_s": round(time.perf_counter() - t_start, 3),
                },
                active_object_class=self.last_object_class,
            )

        text_resp = self.answer_text_query(transcript, detections=detections, speak=speak)
        text_resp.mode = "voice_query"
        text_resp.latencies["asr_s"] = asr_res.latency_s
        text_resp.latencies["total_s"] = round(time.perf_counter() - t_start, 3)
        return text_resp
