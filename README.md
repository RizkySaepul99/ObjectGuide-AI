# ObjectGuide AI

**ObjectGuide AI** adalah aplikasi asistif pengenalan objek dan panduan suara berbahasa Indonesia untuk membantu penyandang tunanetra mengenali benda di sekitar mereka secara mandiri. Aplikasi ini 100% *open-source* (**Rp0**) dan dapat langsung dicoba melalui peramban ponsel Android tanpa perlu menginstal aplikasi dari toko aplikasi maupun menyalakan server laptop.

## Coba Langsung di HP (Live Demo)

Buka tautan berikut menggunakan **Google Chrome di Android**:

**[https://rizkysaepul99.github.io/ObjectGuide-AI/](https://www.google.com/search?q=https%3A%2F%2Frizkysaepul99.github.io%2FObjectGuide-AI%2F)**

> **Catatan:** Seluruh proses deteksi berjalan **100% on-device di dalam HP** menggunakan ONNX Runtime Web (SIMD WebAssembly) dan suara Web Speech API Bahasa Indonesia. Gambar kamera tidak pernah dikirim ke server mana pun.

---

## Fitur Utama

- **Deteksi Kamera Langsung (Live On-Device):** Mengenali 21 kelas objek rumah tangga, ruangan, dan navigasi tanpa perlu memotret manual.
- **Panduan Suara Bahasa Indonesia:** Membacakan nama objek, arah posisi (**kiri**, **tengah**, atau **kanan**), serta perkiraan kedekatan kualitatif (**dekat**, **sedang**, **jauh**).
- **Pemilih Lensa Kamera Belakang:** Dilengkapi tombol **Ganti Lensa Kamera** untuk berpindah dari lensa *ultrawide* (0,5x) ke lensa utama (1x) pada ponsel Android multi-kamera.
- **Mode Interaksi Tanya-Jawab Suara (Desktop/Streamlit):** Mendukung perintah suara dua arah berbahasa Indonesia menggunakan **Whisper-small Multilingual** dan sintesis suara **Meta MMS-TTS (`facebook/mms-tts-ind`)**.

---

## Cara Menggunakan Aplikasi di HP (Mobile PWA)

1. Buka **[https://rizkysaepul99.github.io/ObjectGuide-AI/](https://www.google.com/search?q=https%3A%2F%2Frizkysaepul99.github.io%2FObjectGuide-AI%2F)** di **Google Chrome (Android)**.
2. Pada pembukaan pertama, tunggu beberapa detik hingga model AI (`best.onnx`, 42,59 MB) selesai dimuat ke memori peramban.
3. Tekan tombol **Mulai Kamera & Suara**, lalu pilih **Izinkan (Allow)** saat peramban meminta akses kamera.
4. Arahkan kamera belakang secara perlahan ke benda di sekitar Anda. Aplikasi akan menampilkan kotak deteksi sekaligus membacakan nama objek beserta arahnya dalam Bahasa Indonesia.
5. Jika tampilan kamera terasa terlalu lebar atau jauh, tekan tombol **Ganti Lensa Kamera** untuk beralih ke lensa utama 1x.
6. *(Opsional)* Ketuk ikon titik tiga di kanan atas Chrome → pilih **Tambahkan ke Layar Utama (Add to Home Screen)** agar ObjectGuide AI dapat dibuka langsung seperti aplikasi biasa.

### Tips Agar Deteksi Lebih Akurat
- Gunakan pencahayaan ruangan yang cukup terang dan tidak membelakangi cahaya kuat.
- Gerakkan kamera secara perlahan agar gambar tidak buram (*motion blur*).
- Jaga jarak sekitar 0,5 hingga 2 meter untuk objek rumah tangga seperti teko, magic com, gelas, dan botol.

---

## Daftar 21 Objek yang Dapat Dikenali

| Kategori | Objek (Bahasa Indonesia) | Label Model |
| :--- | :--- | :--- |
| **Peralatan Dapur & Minum** | Teko, Magic Com, Gelas, Botol | `kettle`, `rice_cooker`, `cup`, `bottle` |
| **Perabot & Navigasi Ruangan** | Pintu, Tangga, Kursi, Meja, Jendela | `door`, `stairs`, `chair`, `table`, `window` |
| **Elektronik & Benda Harian** | Ponsel, Laptop, Remot, Buku, Tas Ransel, Jam, Payung | `mobile_phone`, `laptop`, `remote_control`, `book`, `backpack`, `clock`, `umbrella` |
| **Manusia & Kendaraan** | Orang, Mobil, Sepeda Motor, Bus, Kendaraan Lain | `person`, `car`, `motorcycle`, `bus`, `vehicle` |

---

## Cara Menjalankan Mode Tanya-Jawab Suara di Laptop (Streamlit)

Jika Anda ingin menjalankan mode interaksi suara dua arah (*Voice Q&A*) menggunakan **Whisper-small** (ASR) dan **MMS-TTS** (TTS) secara lokal di komputer:

### 1. Prasyarat
- Python 3.12
- RAM minimal 8 GB (GPU NVIDIA CUDA direkomendasikan untuk inferensi cepat, namun tetap dapat berjalan di CPU)

### 2. Instalasi

```powershell
git clone https://github.com/rizkysaepul99/ObjectGuide-AI.git
cd ObjectGuide-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Menjalankan Aplikasi

```powershell
streamlit run app/main.py
```

Setelah terbuka di browser (`http://localhost:8501`):
1. Unggah gambar atau ambil foto melalui kamera.
2. Rekam perintah suara berbahasa Indonesia melalui mikrofon, misalnya:
   - *"Di depan ada apa?"*
   - *"Ada berapa kursi?"*
   - *"Di mana botol?"*
   - *"Jelaskan laptop"*
3. Sistem akan menjawab dalam bentuk teks sekaligus memutar audio Bahasa Indonesia dari MMS-TTS.

---

## Ringkasan Performa Model

| Model | Cakupan | mAP50 | mAP50-95 | Catatan Performa Utama |
| :--- | :---: | :---: | :---: | :--- |
| **Fine-Tuned YOLOv8n** (`best.pt`) | 10 Kelas (Open Images V6) | 0,5212 | 0,3918 | Unggul dari baseline COCO (`0,4274`) |
| **Custom YOLOv8s PWA** (`best.onnx`) | 21 Kelas (Val / Test) | 0,634 / 0,616 | 0,501 / 0,497 | Teko `0,961` (val), Magic Com `0,930` (val) / `1,000` (test), Tangga `0,869` (val) |

---

## Teknologi & Kredit Sumber Terbuka

- **Deteksi Objek:** [Ultralytics YOLOv8](https://www.google.com/search?q=https%3A%2F%2Fdocs.ultralytics.com) (AGPL-3.0) & [ONNX Runtime Web](https://www.google.com/search?q=https%3A%2F%2Fonnxruntime.ai%2Fdocs%2Ftutorials%2Fweb%2F) (MIT)
- **Pengenalan Suara:** [faster-whisper](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FSYSTRAN%2Ffaster-whisper) (MIT)
- **Sintesis Suara:** [Meta MMS-TTS Bahasa Indonesia](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Ffacebook%2Fmms-tts-ind) (CC BY-NC 4.0)
- **Dataset Terbuka (CC BY 4.0):** Open Images Dataset V6 (via FiftyOne) serta dataset Roboflow Universe (*Kettle*, *Rice Cooker*, dan *Blind Help*)

## Pengembang

Dikembangkan oleh **Muhammad Rizky Saepul Putra** — Program Studi Sarjana Terapan Teknik Telekomunikasi (4B-TNK), Politeknik Negeri Bandung (POLBAN).
