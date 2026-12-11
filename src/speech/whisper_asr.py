"""Wrapper faster-whisper (Whisper-small Multilingual, CPU int8) untuk ObjectGuide AI."""

from __future__ import annotations

import argparse
import io
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_YAML = PROJECT_ROOT / "configs" / "model_config.yaml"
TARGET_SR = 16000


@dataclass
class TranscriptionResult:
    """Hasil transkripsi suara perintah bahasa Indonesia."""

    text: str
    language: str
    latency_s: float
    duration_s: float


def _resample_mono_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Ubah audio ke mono float32 16 kHz."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1).astype(np.float32)
    if orig_sr == TARGET_SR or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)

    from scipy.signal import resample_poly

    g = math.gcd(int(orig_sr), TARGET_SR)
    up = TARGET_SR // g
    down = int(orig_sr) // g
    resampled = resample_poly(arr, up, down).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def decode_audio_to_16k_float32(
    audio_input: str | Path | bytes | bytearray | np.ndarray,
    suffix: str = ".wav",
) -> np.ndarray:
    """Decode WAV/OGG/FLAC/WEBM/MP3/M4A menjadi array float32 mono 16 kHz tanpa error metadata_errors PyAV."""
    if isinstance(audio_input, np.ndarray):
        arr = np.asarray(audio_input, dtype=np.float32).squeeze()
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1).astype(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)

    # 1. Coba soundfile dulu (sangat cepat & bebas konflik PyAV untuk WAV/FLAC/OGG)
    try:
        import soundfile as sf

        if isinstance(audio_input, (bytes, bytearray)):
            data, sr = sf.read(io.BytesIO(audio_input), dtype="float32", always_2d=False)
        else:
            data, sr = sf.read(str(audio_input), dtype="float32", always_2d=False)
        return _resample_mono_16k(data, int(sr))
    except Exception:
        pass

    # 2. Fallback PyAV (untuk WEBM/MP3/M4A dari browser HP) TANPA argumen metadata_errors
    import av

    temp_path: str | None = None
    try:
        if isinstance(audio_input, (bytes, bytearray)):
            ext = suffix if suffix.startswith(".") else f".{suffix}"
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(audio_input)
                temp_path = tmp.name
            source = temp_path
        else:
            source = str(audio_input)

        resampler = av.audio.resampler.AudioResampler(
            format="fltp",
            layout="mono",
            rate=TARGET_SR,
        )
        chunks: list[np.ndarray] = []
        with av.open(source, mode="r") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                return np.zeros(0, dtype=np.float32)
            stream = audio_streams[0]
            for frame in container.decode(stream):
                for resampled_frame in resampler.resample(frame):
                    chunks.append(resampled_frame.to_ndarray().reshape(-1).astype(np.float32))
            for resampled_frame in resampler.resample(None):
                chunks.append(resampled_frame.to_ndarray().reshape(-1).astype(np.float32))

        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


class WhisperASR:
    """ASR lokal berbasis faster-whisper small multilingual pada CPU int8 (0 MB VRAM)."""

    def __init__(
        self,
        model_yaml: Path | str = DEFAULT_MODEL_YAML,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        language: str | None = None,
        lazy_load: bool = False,
    ) -> None:
        cfg = yaml.safe_load(Path(model_yaml).read_text(encoding="utf-8"))["asr"]
        self.model_size: str = model_size or str(cfg.get("model_size", "small"))
        self.device: str = device or str(cfg.get("device", "cpu"))
        self.compute_type: str = compute_type or str(cfg.get("compute_type", "int8"))
        self.language: str = language or str(cfg.get("language", "id"))
        self.vad_filter: bool = bool(cfg.get("vad_filter", True))
        self.beam_size: int = int(cfg.get("beam_size", 5))
        self.model: Any = None

        if not lazy_load:
            self.load()

    def load(self) -> None:
        """Muat model faster-whisper ke CPU int8."""
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

    def transcribe(
        self,
        audio_input: str | Path | bytes | np.ndarray,
        suffix: str = ".wav",
        vad_filter: bool | None = None,
    ) -> TranscriptionResult:
        """Transkripsikan file audio, bytes browser (wav/webm/ogg/mp3), atau array float32 16 kHz."""
        if self.model is None:
            self.load()

        use_vad = self.vad_filter if vad_filter is None else bool(vad_filter)
        audio_16k = decode_audio_to_16k_float32(audio_input, suffix=suffix)

        if audio_16k.size == 0:
            return TranscriptionResult(text="", language=self.language, latency_s=0.0, duration_s=0.0)

        t0 = time.perf_counter()
        segments, info = self.model.transcribe(
            audio_16k,
            language=self.language,
            vad_filter=use_vad,
            beam_size=self.beam_size,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        latency_s = time.perf_counter() - t0
        duration_s = float(getattr(info, "duration", len(audio_16k) / float(TARGET_SR)) or 0.0)

        return TranscriptionResult(
            text=text,
            language=str(getattr(info, "language", self.language)),
            latency_s=round(latency_s, 3),
            duration_s=round(duration_s, 2),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Uji CLI WhisperASR (faster-whisper small CPU int8).")
    parser.add_argument("audio_file", help="Path file audio (.wav/.mp3/.webm/.ogg).")
    parser.add_argument("--no-vad", action="store_true", help="Nonaktifkan VAD filter.")
    args = parser.parse_args()

    asr = WhisperASR()
    res = asr.transcribe(Path(args.audio_file), vad_filter=not args.no_vad)
    print(f"Teks     : {res.text}")
    print(f"Bahasa   : {res.language}")
    print(f"Durasi   : {res.duration_s} s")
    print(f"Latensi  : {res.latency_s} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
