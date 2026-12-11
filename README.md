# ObjectGuide AI

**Judul Proyek (Final):**
**Pengembangan Sistem Pengenalan Objek bagi Penyandang Tunanetra Berbasis YOLOv8n dengan Interaksi Suara Menggunakan Whisper-small Multilingual dan MMS-TTS Bahasa Indonesia.**

## Ringkasan Sistem (MVP — Biaya Rp0)

- **Deteksi Objek:** YOLOv8n (`ultralytics`, AGPL-3.0) fine-tuned pada subset Open Images V6 (10 kelas target), berjalan di GPU NVIDIA RTX 5050 Laptop GPU.
- **Interaksi Suara (ASR):** Whisper-small Multilingual via `faster-whisper` (MIT), berjalan di CPU Ryzen 9 (`int8`, 0 MB VRAM).
- **Sintesis Suara (TTS):** MMS-TTS Bahasa Indonesia (`facebook/mms-tts-ind`, CC-BY-NC 4.0, atribusi Meta AI), berjalan di CPU (0 MB VRAM).
- **Intent & Spasial:** Rule-based + `rapidfuzz` (4 intent wajib + disambiguasi kata tunjuk *"itu"*), serta posisi relatif 2D (`kiri`, `tengah`, `kanan`) tanpa klaim pengukuran jarak metrik.
- **Antarmuka Mobile:** Streamlit ramah Android TalkBack, diakses dari Chrome HP Android via Cloudflare Quick Tunnel HTTPS (`cloudflared`, Rp0 tanpa akun).

## Hasil Evaluasi Aktual YOLOv8n (Held-Out Test Set: 152 Gambar, 340 Objek)

| Model | Precision | Recall | mAP50 | mAP50-95 | Inferensi |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Pretrained YOLOv8n (COCO) | 0.3594 | 0.4447 | 0.4274 | 0.3444 | 4.2 ms |
| **Fine-Tuned YOLOv8n (`models/detection/best.pt`)** | **0.5540** | **0.5407** | **0.5212** | **0.3918** | **3.7 ms** |

## Cara Menjalankan Demo & Pengujian

```powershell
# 1. Jalankan seluruh unit test Tahap 1-4
.\.venv\Scripts\python.exe -m pytest tests\ -v

# 2. Jalankan benchmark aktual & simpan sampel output (gambar + audio WAV)
.\.venv\Scripts\python.exe scripts\benchmark_system.py --num-images 5

# 3. Jalankan aplikasi demo mobile HTTPS (Cloudflare Quick Tunnel)
powershell -ExecutionPolicy Bypass -File scripts\run_mobile_demo.ps1 -Mode tunnel

# 4. Kemas ZIP pengumpulan Tugas Besar (Dataset + Notebook .ipynb + Model + Output + Catatan Notepad)
.\.venv\Scripts\python.exe scripts\build_submission_zip.py
```

## Status Roadmap

- [x] **Tahap 0:** Persiapan Lingkungan Bersih & Audit Lokal
- [x] **Tahap 1:** Pondasi Konfigurasi & Vertical Slice MVP Mobile
- [x] **Tahap 2:** Kurasi Dataset Open Images V6, Fine-Tuning YOLOv8n, & Modul Visi
- [x] **Tahap 3:** Pipeline Interaksi Suara (Whisper-small ASR, Intent Router, & MMS-TTS)
- [x] **Tahap 4:** Integrasi Penuh, Aksesibilitas TalkBack, Benchmark Aktual, Notebook `.ipynb`, & Paket Pengumpulan
