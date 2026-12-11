# Laporan Audit Lingkungan Lokal — ObjectGuide AI (Tahap 0)

- **Waktu Audit:** `2026-12-11 02:09:17`
- **Direktori Proyek:** `C:\Users\Eizkt\OneDrive\Documents\MK Semester 6\MK Machine Learning AI\TugasBesar\ObjectGuide-AI` (PERINGATAN: Folder berada di dalam OneDrive!)

## 1. Spesifikasi Perangkat & Python

| Parameter | Nilai Aktual |
| :--- | :--- |
| OS | Windows-11-10.0.26300-SP0 |
| CPU | AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD (16 physical / 32 logical) |
| RAM Total / Tersedia | 15.21 GB / 2.43 GB |
| Python | `3.12.10` (`C:\Users\Eizkt\OneDrive\Documents\MK Semester 6\MK Machine Learning AI\TugasBesar\ObjectGuide-AI\.venv\Scripts\python.exe`) |
| PyTorch / CUDA | `2.14.1+cu130` / CUDA `13.0` |
| GPU & VRAM | NVIDIA GeForce RTX 5050 Laptop GPU (7.96 GB) |
| CUDA Smoke Test | PASS (302.04 ms) |

## 2. Versi & Lisensi Paket Terpasang

| Paket | Versi Aktual | Lisensi (Metadata) |
| :--- | :--- | :--- |
| `torch` | `2.14.1+cu130` | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-C... |
| `torchvision` | `0.29.1+cu130` | BSD |
| `ultralytics` | `8.4.233` | AGPL-3.0 |
| `faster-whisper` | `1.2.1` | MIT |
| `ctranslate2` | `4.9.2` | MIT |
| `transformers` | `5.27.0` | Apache 2.0 License |
| `streamlit` | `1.68.0` | Apache-2.0 |
| `opencv-python` | `5.1.0.95` | Apache 2.0 |
| `rapidfuzz` | `3.14.7` | MIT |
| `fiftyone` | `1.22.1` | Apache |
| `av` | `19.0.2` | BSD-3-Clause |
| `soundfile` | `0.14.0` | BSD 3-Clause License |
| `scipy` | `1.18.1` | Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Devel... |
| `numpy` | `2.2.6` | Copyright (c) 2005-2024, NumPy Developers.  All rights re... |
| `psutil` | `7.2.2` | BSD-3-Clause |
| `pytest` | `9.2.0` | MIT |

## 3. Hasil Benchmark Muat & Inferensi 3 Model AI

| Model | Device | Status | Waktu Muat | Waktu Inferensi | Puncak VRAM | Catatan |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| YOLOv8n (yolov8n.pt) | `cuda:0` | **PASS** | 6.43 s | 33.97 ms | 79.1 MB | Deteksi dummy OK (0 kotak pada kanvas hitam) |
| Whisper-small Multilingual (faster-whisper) | `cpu (int8)` | **PASS** | 3.61 s | 4.92 s | 0.0 MB | Bahasa='id', output dummy='Terima kasih kerana menonton.' |
| MMS-TTS Bahasa Indonesia (facebook/mms-tts-ind) | `cpu` | **PASS** | 2.51 s | 1.65 s | 0.0 MB | Audio 3.46 detik @ 16000 Hz berhasil disintesis |

## 4. Gerbang Kelulusan (Exit Criteria) Tahap 0

- [x] Virtual environment menggunakan Python 3.12 (`3.12.10`).
- [x] `torch.cuda.is_available() == True` dan CUDA smoke test lulus.
- [x] Ketiga model AI (YOLOv8n GPU, Whisper-small CPU int8, MMS-TTS CPU) lulus uji muat & inferensi dummy.
- [x] `docs/local_audit_report.md` terisi data aktual.
