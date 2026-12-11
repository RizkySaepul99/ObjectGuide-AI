"""ObjectGuide AI - Aplikasi MVP Final (Ramah Android TalkBack, Mode 1-Tap & Mode Tanya Suara)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from PIL import Image

from src.detection.detector import ObjectDetector
from src.pipeline import ObjectGuidePipeline
from src.spatial.spatial_analysis import classify_horizontal_position
from src.speech.mms_tts import MMSTTS
from src.speech.whisper_asr import WhisperASR


@st.cache_resource
def load_models() -> tuple[ObjectDetector, WhisperASR, MMSTTS]:
    detector = ObjectDetector(lazy_load=False)
    asr = WhisperASR(lazy_load=False)
    tts = MMSTTS(lazy_load=False)
    return detector, asr, tts


def init_session_state() -> None:
    defaults = {
        "detections": [],
        "annotated_rgb": None,
        "last_response_text": "",
        "last_wav_bytes": None,
        "last_transcript": "",
        "last_intent": "",
        "last_latencies": {},
        "last_object_class": None,
        "last_image_sig": None,
        "last_audio_sig": None,
        "replay_counter": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main() -> None:
    st.set_page_config(
        page_title="ObjectGuide AI",
        page_icon="O",
        layout="centered",
    )

    st.markdown(
        """
        <style>
        .stButton > button {
            min-height: 3.6rem;
            font-size: 1.15rem;
            font-weight: 700;
            width: 100%;
            border-radius: 10px;
        }
        .answer-box {
            background-color: #111827;
            color: #F9FAFB;
            border: 2px solid #38BDF8;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            font-size: 1.15rem;
            line-height: 1.55;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    init_session_state()

    st.title("ObjectGuide AI")
    st.caption(
        "Asisten Pengenalan Objek Berbahasa Indonesia (YOLOv8n GPU + Whisper-small CPU + MMS-TTS CPU)."
    )

    with st.spinner("Memuat model AI (hanya sekali saat awal)..."):
        detector, asr, tts = load_models()

    pipeline = ObjectGuidePipeline(detector=detector, asr=asr, tts=tts)
    pipeline.last_object_class = st.session_state["last_object_class"]

    with st.sidebar:
        st.header("Pengaturan")
        conf_threshold = st.slider(
            "Ambang Confidence (default 0.25)",
            min_value=0.10,
            max_value=0.90,
            value=0.25,
            step=0.05,
        )
        autoplay_audio = st.checkbox("Putar jawaban suara otomatis", value=True)
        st.divider()
        st.write(f"**Model Deteksi:** `{detector.weights_path.name}` ({detector.device})")
        st.write(f"**ASR:** `whisper-{asr.model_size}` ({asr.device}/{asr.compute_type})")
        st.write(f"**TTS:** `{tts.model_id}` ({tts.device})")

    # Panel Jawaban Suara Utama di bagian paling atas agar mudah dijangkau Android TalkBack
    if st.session_state["last_response_text"]:
        st.subheader("Jawaban Suara Aktif")
        st.markdown(
            f"<div class='answer-box' role='status'>{st.session_state['last_response_text']}</div>",
            unsafe_allow_html=True,
        )
        if st.session_state["last_wav_bytes"]:
            st.audio(
                st.session_state["last_wav_bytes"],
                format="audio/wav",
                autoplay=autoplay_audio,
            )
            if st.button("Putar Ulang Suara", type="primary"):
                st.session_state["replay_counter"] += 1
                st.audio(
                    st.session_state["last_wav_bytes"],
                    format="audio/wav",
                    autoplay=True,
                )

        if st.session_state["last_transcript"]:
            st.caption(
                f"Transkrip suara: \"{st.session_state['last_transcript']}\" | Intent: `{st.session_state['last_intent']}`"
            )
        if st.session_state["last_latencies"]:
            lat_str = " | ".join(
                f"{k}: {v}" for k, v in st.session_state["last_latencies"].items()
            )
            st.caption(f"Latensi aktual -> {lat_str}")

    # ==========================================================
    # BAGIAN 1: MODE CEPAT 1-TAP (DETEKSI & BICARA)
    # ==========================================================
    st.header("1. Mode Cepat 1-Tap (Deteksi & Bicara)")
    st.write(
        "Ambil foto atau unggah gambar untuk langsung mengenali objek, posisi kiri/tengah/kanan, dan mendengarkan deskripsi suara."
    )

    tab_cam, tab_up = st.tabs(["Kamera Langsung", "Unggah Gambar (Kamera 1x HP)"])
    img_file = None
    with tab_cam:
        cam_img = st.camera_input("Ambil foto objek di depan Anda")
        if cam_img is not None:
            img_file = cam_img
    with tab_up:
        up_img = st.file_uploader(
            "Unggah atau potret lewat aplikasi kamera 1x bawaan HP",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if up_img is not None:
            img_file = up_img

    if img_file is not None:
        raw_img_bytes = img_file.getvalue()
        img_sig = (len(raw_img_bytes), getattr(img_file, "name", "cam"), conf_threshold)
        if st.session_state["last_image_sig"] != img_sig:
            with st.spinner("Mendeteksi objek dan membuat suara deskripsi..."):
                pil_img = Image.open(img_file).convert("RGB")
                resp = pipeline.analyze_image_1tap(
                    pil_img,
                    conf_threshold=conf_threshold,
                    speak=True,
                )
            st.session_state["detections"] = resp.detections
            st.session_state["annotated_rgb"] = resp.annotated_rgb
            st.session_state["last_response_text"] = resp.response_text
            st.session_state["last_wav_bytes"] = resp.wav_bytes
            st.session_state["last_transcript"] = ""
            st.session_state["last_intent"] = "describe_scene (1-Tap)"
            st.session_state["last_latencies"] = resp.latencies
            st.session_state["last_object_class"] = resp.active_object_class
            st.session_state["last_image_sig"] = img_sig
            st.rerun()

    if st.session_state["annotated_rgb"] is not None:
        st.image(
            st.session_state["annotated_rgb"],
            caption="Visualisasi Deteksi YOLOv8n",
            use_container_width=True,
        )
        dets = st.session_state["detections"]
        if dets:
            with st.expander(f"Rincian {len(dets)} Objek Terdeteksi", expanded=False):
                for obj in dets:
                    pos = classify_horizontal_position(obj.center_x_ratio)
                    st.write(
                        f"- **{obj.name_id}** (`{obj.class_name}`) — posisi **{pos}**, confidence `{obj.confidence:.2f}`"
                    )

    # ==========================================================
    # BAGIAN 2: MODE TANYA SUARA (WHISPER-SMALL + INTENT + MMS-TTS)
    # ==========================================================
    st.header("2. Mode Tanya Suara")
    st.write(
        "Tanyakan: *\"Ada apa di depan saya?\"*, *\"Berapa jumlah botol?\"*, *\"Di mana laptop?\"*, atau *\"Apa fungsi itu?\"*"
    )

    audio_rec = st.audio_input("Tekan untuk merekam pertanyaan suara Anda")
    audio_up = st.file_uploader(
        "Atau unggah rekaman suara (cadangan)",
        type=["wav", "mp3", "webm", "ogg", "m4a"],
    )
    active_audio = audio_rec if audio_rec is not None else audio_up

    if active_audio is not None:
        raw_audio = active_audio.getvalue()
        audio_name = getattr(active_audio, "name", "rec.wav")
        suffix = Path(audio_name).suffix or ".wav"
        audio_sig = (len(raw_audio), audio_name)
        if st.session_state["last_audio_sig"] != audio_sig:
            with st.spinner("Mengenali perintah suara (Whisper-small CPU) dan menyiapkan jawaban..."):
                resp = pipeline.answer_voice_query(
                    raw_audio,
                    detections=st.session_state["detections"],
                    audio_suffix=suffix,
                    speak=True,
                )
            st.session_state["last_response_text"] = resp.response_text
            st.session_state["last_wav_bytes"] = resp.wav_bytes
            st.session_state["last_transcript"] = resp.transcript or ""
            st.session_state["last_intent"] = (
                resp.intent_result.intent if resp.intent_result else "fallback"
            )
            st.session_state["last_latencies"] = resp.latencies
            st.session_state["last_object_class"] = resp.active_object_class
            st.session_state["last_audio_sig"] = audio_sig
            st.rerun()

    with st.expander("Cadangan Input Teks (Uji Cepat Tanpa Mikrofon)", expanded=False):
        quick_text = st.text_input(
            "Ketik perintah bahasa Indonesia",
            placeholder="Contoh: Apa fungsi benda itu?",
        )
        if st.button("Kirim Perintah Teks") and quick_text.strip():
            with st.spinner("Memproses perintah dan menyintesis suara..."):
                resp = pipeline.answer_text_query(
                    quick_text.strip(),
                    detections=st.session_state["detections"],
                    speak=True,
                )
            st.session_state["last_response_text"] = resp.response_text
            st.session_state["last_wav_bytes"] = resp.wav_bytes
            st.session_state["last_transcript"] = resp.transcript or ""
            st.session_state["last_intent"] = (
                resp.intent_result.intent if resp.intent_result else "text"
            )
            st.session_state["last_latencies"] = resp.latencies
            st.session_state["last_object_class"] = resp.active_object_class
            st.rerun()


if __name__ == "__main__":
    main()
