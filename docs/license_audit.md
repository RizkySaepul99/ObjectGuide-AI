# Audit Lisensi & Kepatuhan Biaya Rp0 — ObjectGuide AI

Dokumen ini mencatat lisensi seluruh pustaka, model AI, dataset, dan utilitas yang digunakan dalam proyek **ObjectGuide AI** untuk memastikan kepatuhan penuh terhadap kebijakan **biaya Rp0** serta kewajiban atribusi/lisensi.

| Komponen | Teknologi / Sumber | Biaya | Lisensi | Kewajiban & Catatan Kepatuhan |
| :--- | :--- | :---: | :--- | :--- |
| Object Detection | **YOLOv8n** (`ultralytics`) | Rp0 | **AGPL-3.0** | Jika aplikasi didistribusikan atau dijalankan sebagai layanan jaringan publik, kode sumber proyek wajib mematuhi ketentuan AGPL-3.0. |
| Speech Recognition (ASR) | **Whisper-small Multilingual** via `faster-whisper` (`Systran`) | Rp0 | **MIT** | Bobot model menggunakan `openai/whisper-small` multilingual (MIT). Dijalankan di CPU (`int8`). |
| Text-to-Speech (TTS) | **MMS-TTS Bahasa Indonesia** (`facebook/mms-tts-ind`) | Rp0 | **CC-BY-NC 4.0** | Khusus **non-komersial** (sesuai proyek akademik/riset) dengan atribusi wajib kepada **Meta AI (Massively Multilingual Speech)**. |
| Dataset Objek | **Open Images V6** (subset 10 kelas) | Rp0 | Gambar: mayoritas **CC BY 2.0**; Anotasi: **CC BY 4.0** | Lisensi dan URL sumber per gambar wajib dicatat di `data/metadata/licenses.csv` dan `data/metadata/dataset_sources.csv` pada Tahap 2. |
| Alat Kurasi Dataset | **FiftyOne** (`voxel51`) | Rp0 | **Apache-2.0** | Digunakan lokal untuk mengunduh & memfilter subset Open Images V6 secara otomatis. |
| Deep Learning Framework | **PyTorch** (`torch`, `torchvision`, `torchaudio`) | Rp0 | **BSD-3-Clause** | Versi CUDA 13.0 (`cu130`) lokal pada GPU RTX 5050. |
| Intent & Fuzzy Matching | **RapidFuzz** + Python standar | Rp0 | **MIT** | Rule-based lokal tanpa LLM atau API eksternal berbayar. |
| Computer Vision | **OpenCV** (`opencv-python`), **Pillow** | Rp0 | **Apache-2.0** / **HPND** | Analisis spasial 2D dan pengolahan gambar lokal. |
| Antarmuka Web | **Streamlit** | Rp0 | **Apache-2.0** | Dijalankan lokal di laptop, ramah Android TalkBack. |
| Tunnel HTTPS Mobile | **Cloudflare Quick Tunnel** (`cloudflared`) | Rp0 | **Apache-2.0** | Tanpa akun dan tanpa kartu kredit untuk akses kamera/mikrofon HTTPS di browser HP Android. |

## Ringkasan Kepatuhan

1. **Biaya Aktual:** Rp0 (nol layanan berbayar, nol API berbayar, nol cloud GPU berbayar).
2. **Penggunaan Akademik Non-Komersial:** Sesuai dengan batasan **CC-BY-NC 4.0** milik Meta AI MMS-TTS.
3. **Atribusi Wajib di Dokumentasi Akhir:** Sertakan atribusi untuk Meta AI (MMS-TTS), Ultralytics (YOLOv8), OpenAI & Systran (Whisper / faster-whisper), serta Google Open Images V6 (CC BY 2.0 / CC BY 4.0).
