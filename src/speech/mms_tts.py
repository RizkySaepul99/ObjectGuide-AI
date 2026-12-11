"""Wrapper MMS-TTS Bahasa Indonesia (facebook/mms-tts-ind, CPU) untuk ObjectGuide AI."""

from __future__ import annotations

import argparse
import io
import re
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_YAML = PROJECT_ROOT / "configs" / "model_config.yaml"


@dataclass
class TTSResult:
    """Hasil sintesis suara WAV 16 kHz Bahasa Indonesia."""

    wav_bytes: bytes
    sample_rate: int
    duration_s: float
    latency_s: float
    text: str


def clean_text_for_tts(text: str) -> str:
    """Bersihkan simbol markdown atau karakter non-ucap agar hasil MMS-TTS alami."""
    cleaned = re.sub(r"[*_`#~\[\]]+", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def waveform_to_wav_bytes(waveform: np.ndarray, sample_rate: int) -> bytes:
    """Konversi array audio float32 (-1..1) menjadi bytes WAV PCM 16-bit mono."""
    arr = np.asarray(waveform, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr[0]
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 1.0:
        arr = arr / peak
    pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class MMSTTS:
    """Sintesis suara lokal bahasa Indonesia berbasis facebook/mms-tts-ind pada CPU (0 MB VRAM)."""

    def __init__(
        self,
        model_yaml: Path | str = DEFAULT_MODEL_YAML,
        model_id: str | None = None,
        lazy_load: bool = False,
    ) -> None:
        cfg = yaml.safe_load(Path(model_yaml).read_text(encoding="utf-8"))["tts"]
        self.model_id: str = model_id or str(cfg.get("model_id", "facebook/mms-tts-ind"))
        self.device: str = "cpu"
        self.sample_rate: int = int(cfg.get("sample_rate", 16000))
        self.tokenizer: Any = None
        self.model: Any = None

        if not lazy_load:
            self.load()

    def load(self) -> None:
        """Muat tokenizer dan VitsModel MMS-TTS ke CPU."""
        from transformers import AutoTokenizer, VitsModel

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = VitsModel.from_pretrained(self.model_id)
        self.model.to("cpu")
        self.model.eval()
        self.sample_rate = int(self.model.config.sampling_rate)

    def synthesize(self, text: str) -> TTSResult:
        """Ubah kalimat bahasa Indonesia menjadi bytes WAV siap putar di Streamlit/HP."""
        if self.model is None or self.tokenizer is None:
            self.load()

        import torch

        cleaned = clean_text_for_tts(text)
        if not cleaned:
            cleaned = "Tidak ada teks untuk dibacakan."

        t0 = time.perf_counter()
        inputs = self.tokenizer(cleaned, return_tensors="pt")
        with torch.no_grad():
            waveform = self.model(**inputs).waveform.squeeze().cpu().numpy()
        latency_s = time.perf_counter() - t0

        wav_bytes = waveform_to_wav_bytes(waveform, self.sample_rate)
        duration_s = float(len(waveform)) / float(self.sample_rate) if self.sample_rate > 0 else 0.0

        return TTSResult(
            wav_bytes=wav_bytes,
            sample_rate=self.sample_rate,
            duration_s=round(duration_s, 2),
            latency_s=round(latency_s, 3),
            text=cleaned,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Uji CLI MMSTTS (facebook/mms-tts-ind CPU).")
    parser.add_argument("text", help="Kalimat bahasa Indonesia yang akan disintesis.")
    parser.add_argument("--out", default="test_mms_tts.wav", help="Path file output WAV.")
    args = parser.parse_args()

    tts = MMSTTS()
    res = tts.synthesize(args.text)
    out_path = Path(args.out)
    out_path.write_bytes(res.wav_bytes)
    print(f"Tersimpan : {out_path.resolve()}")
    print(f"Durasi    : {res.duration_s} s @ {res.sample_rate} Hz")
    print(f"Latensi   : {res.latency_s} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
