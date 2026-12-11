#!/usr/bin/env python3
"""Tahap 0: Audit lingkungan lokal (GPU/CUDA/RAM/Paket) & benchmark muat 3 model AI."""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

KEY_PACKAGES = [
    "torch",
    "torchvision",
    "ultralytics",
    "faster-whisper",
    "ctranslate2",
    "transformers",
    "streamlit",
    "opencv-python",
    "rapidfuzz",
    "fiftyone",
    "av",
    "soundfile",
    "scipy",
    "numpy",
    "psutil",
    "pytest",
]


def get_system_info() -> dict[str, Any]:
    """Kumpulkan informasi OS, CPU, RAM, Python, dan direktori kerja."""
    import psutil

    mem = psutil.virtual_memory()
    cwd = str(Path.cwd().resolve())
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "Unknown",
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cwd": cwd,
        "in_onedrive": "onedrive" in cwd.lower(),
    }


def check_cuda_and_smoke_test() -> dict[str, Any]:
    """Periksa PyTorch CUDA dan jalankan operasi matriks kecil di GPU."""
    info: dict[str, Any] = {
        "torch_version": "NOT INSTALLED",
        "cuda_version": "N/A",
        "cuda_available": False,
        "gpu_name": "N/A",
        "vram_total_gb": 0.0,
        "smoke_test_passed": False,
        "smoke_test_ms": None,
        "error": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = str(torch.version.cuda)
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_total_gb"] = round(props.total_memory / (1024**3), 2)

            t0 = time.perf_counter()
            a = torch.randn((512, 512), device="cuda", dtype=torch.float16)
            b = torch.randn((512, 512), device="cuda", dtype=torch.float16)
            c = torch.matmul(a, b)
            torch.cuda.synchronize()
            _ = float(c[0, 0].item())
            info["smoke_test_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            info["smoke_test_passed"] = True
            del a, b, c
            torch.cuda.empty_cache()
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def collect_packages() -> list[dict[str, str]]:
    """Ambil versi dan lisensi aktual paket terpasang."""
    rows: list[dict[str, str]] = []
    for pkg in KEY_PACKAGES:
        try:
            dist = importlib_metadata.distribution(pkg)
            version = dist.version
            license_str = (
                dist.metadata.get("License-Expression")
                or dist.metadata.get("License")
                or "Check metadata"
            )
            license_clean = " ".join(str(license_str).splitlines()).strip()
            if len(license_clean) > 60:
                license_clean = license_clean[:57] + "..."
            rows.append({"package": pkg, "version": version, "license": license_clean})
        except importlib_metadata.PackageNotFoundError:
            rows.append({"package": pkg, "version": "NOT INSTALLED", "license": "-"})
    return rows


def benchmark_yolo() -> dict[str, Any]:
    """Uji muat & inferensi dummy YOLOv8n di GPU CUDA."""
    result: dict[str, Any] = {
        "model": "YOLOv8n (yolov8n.pt)",
        "device": "cuda:0",
        "status": "FAIL",
        "load_s": None,
        "infer_ms": None,
        "peak_vram_mb": None,
        "note": "",
    }
    try:
        import numpy as np
        import torch
        from ultralytics import YOLO

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA tidak tersedia untuk YOLOv8n.")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        model = YOLO("yolov8n.pt")
        model.to("cuda:0")
        load_s = time.perf_counter() - t0

        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        # Warmup
        _ = model.predict(dummy_img, device=0, verbose=False)
        torch.cuda.synchronize()

        t1 = time.perf_counter()
        preds = model.predict(dummy_img, device=0, verbose=False)
        torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t1) * 1000.0
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

        result.update(
            {
                "status": "PASS",
                "load_s": round(load_s, 2),
                "infer_ms": round(infer_ms, 2),
                "peak_vram_mb": round(peak_vram_mb, 2),
                "note": f"Deteksi dummy OK ({len(preds[0].boxes)} kotak pada kanvas hitam)",
            }
        )
        del model
        torch.cuda.empty_cache()
    except Exception as exc:
        result["note"] = f"{type(exc).__name__}: {exc}"
    return result


def benchmark_whisper() -> dict[str, Any]:
    """Uji muat & transkripsi dummy faster-whisper small multilingual di CPU int8."""
    result: dict[str, Any] = {
        "model": "Whisper-small Multilingual (faster-whisper)",
        "device": "cpu (int8)",
        "status": "FAIL",
        "load_s": None,
        "infer_s": None,
        "peak_vram_mb": 0.0,
        "note": "",
    }
    try:
        import numpy as np
        from faster_whisper import WhisperModel

        t0 = time.perf_counter()
        model = WhisperModel("small", device="cpu", compute_type="int8")
        load_s = time.perf_counter() - t0

        # 2 detik audio dummy 16 kHz (gelombang sinus pelan)
        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        dummy_audio = (0.01 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

        t1 = time.perf_counter()
        segments, info = model.transcribe(dummy_audio, language="id", vad_filter=False)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        infer_s = time.perf_counter() - t1

        result.update(
            {
                "status": "PASS",
                "load_s": round(load_s, 2),
                "infer_s": round(infer_s, 2),
                "peak_vram_mb": 0.0,
                "note": f"Bahasa='{info.language}', output dummy='{text[:40]}'",
            }
        )
        del model
    except Exception as exc:
        result["note"] = f"{type(exc).__name__}: {exc}"
    return result


def benchmark_mms_tts() -> dict[str, Any]:
    """Uji muat & sintesis suara facebook/mms-tts-ind di CPU."""
    result: dict[str, Any] = {
        "model": "MMS-TTS Bahasa Indonesia (facebook/mms-tts-ind)",
        "device": "cpu",
        "status": "FAIL",
        "load_s": None,
        "infer_s": None,
        "peak_vram_mb": 0.0,
        "note": "",
    }
    try:
        import torch
        from transformers import AutoTokenizer, VitsModel

        model_id = "facebook/mms-tts-ind"
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = VitsModel.from_pretrained(model_id)
        model.eval()
        load_s = time.perf_counter() - t0

        sample_text = "Halo, sistem ObjectGuide siap membantu Anda."
        t1 = time.perf_counter()
        inputs = tokenizer(sample_text, return_tensors="pt")
        with torch.no_grad():
            waveform = model(**inputs).waveform
        infer_s = time.perf_counter() - t1

        sr = int(model.config.sampling_rate)
        duration_s = round(waveform.shape[-1] / float(sr), 2)
        result.update(
            {
                "status": "PASS",
                "load_s": round(load_s, 2),
                "infer_s": round(infer_s, 2),
                "peak_vram_mb": 0.0,
                "note": f"Audio {duration_s} detik @ {sr} Hz berhasil disintesis",
            }
        )
        del model, tokenizer
    except Exception as exc:
        result["note"] = f"{type(exc).__name__}: {exc}"
    return result


def render_markdown(
    sys_info: dict[str, Any],
    cuda_info: dict[str, Any],
    packages: list[dict[str, str]],
    benchmarks: list[dict[str, Any]],
) -> str:
    """Bangun laporan Markdown aktual untuk docs/local_audit_report.md."""
    py_ok = sys_info["python_version"].startswith("3.12.")
    cuda_ok = bool(cuda_info["cuda_available"] and cuda_info["smoke_test_passed"])
    models_ok = bool(benchmarks) and all(b["status"] == "PASS" for b in benchmarks)
    onedrive_warn = (
        "PERINGATAN: Folder berada di dalam OneDrive!"
        if sys_info["in_onedrive"]
        else "Aman (di luar OneDrive)"
    )

    lines = [
        "# Laporan Audit Lingkungan Lokal — ObjectGuide AI (Tahap 0)",
        "",
        f"- **Waktu Audit:** `{sys_info['timestamp']}`",
        f"- **Direktori Proyek:** `{sys_info['cwd']}` ({onedrive_warn})",
        "",
        "## 1. Spesifikasi Perangkat & Python",
        "",
        "| Parameter | Nilai Aktual |",
        "| :--- | :--- |",
        f"| OS | {sys_info['os']} |",
        f"| CPU | {sys_info['processor']} ({sys_info['cpu_cores_physical']} physical / {sys_info['cpu_cores_logical']} logical) |",
        f"| RAM Total / Tersedia | {sys_info['ram_total_gb']} GB / {sys_info['ram_available_gb']} GB |",
        f"| Python | `{sys_info['python_version']}` (`{sys_info['python_executable']}`) |",
        f"| PyTorch / CUDA | `{cuda_info['torch_version']}` / CUDA `{cuda_info['cuda_version']}` |",
        f"| GPU & VRAM | {cuda_info['gpu_name']} ({cuda_info['vram_total_gb']} GB) |",
        f"| CUDA Smoke Test | {'PASS (' + str(cuda_info['smoke_test_ms']) + ' ms)' if cuda_info['smoke_test_passed'] else 'FAIL (' + str(cuda_info['error']) + ')'} |",
        "",
        "## 2. Versi & Lisensi Paket Terpasang",
        "",
        "| Paket | Versi Aktual | Lisensi (Metadata) |",
        "| :--- | :--- | :--- |",
    ]
    for row in packages:
        lines.append(f"| `{row['package']}` | `{row['version']}` | {row['license']} |")

    lines.extend(["", "## 3. Hasil Benchmark Muat & Inferensi 3 Model AI", ""])
    if benchmarks:
        lines.extend(
            [
                "| Model | Device | Status | Waktu Muat | Waktu Inferensi | Puncak VRAM | Catatan |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for b in benchmarks:
            load_txt = f"{b['load_s']} s" if b["load_s"] is not None else "-"
            if "infer_ms" in b and b["infer_ms"] is not None:
                infer_txt = f"{b['infer_ms']} ms"
            elif "infer_s" in b and b["infer_s"] is not None:
                infer_txt = f"{b['infer_s']} s"
            else:
                infer_txt = "-"
            vram_txt = f"{b['peak_vram_mb']} MB" if b["peak_vram_mb"] is not None else "-"
            lines.append(
                f"| {b['model']} | `{b['device']}` | **{b['status']}** | {load_txt} | {infer_txt} | {vram_txt} | {b['note']} |"
            )
    else:
        lines.append(
            "_Benchmark model belum dijalankan. Jalankan dengan flag `--benchmark-models`._"
        )

    lines.extend(
        [
            "",
            "## 4. Gerbang Kelulusan (Exit Criteria) Tahap 0",
            "",
            f"- [{'x' if py_ok else ' '}] Virtual environment menggunakan Python 3.12 (`{sys_info['python_version']}`).",
            f"- [{'x' if cuda_ok else ' '}] `torch.cuda.is_available() == True` dan CUDA smoke test lulus.",
            f"- [{'x' if models_ok else ' '}] Ketiga model AI (YOLOv8n GPU, Whisper-small CPU int8, MMS-TTS CPU) lulus uji muat & inferensi dummy.",
            "- [x] `docs/local_audit_report.md` terisi data aktual.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit lingkungan lokal ObjectGuide AI.")
    parser.add_argument(
        "--benchmark-models",
        action="store_true",
        help="Unduh/muat dan uji inferensi dummy YOLOv8n (GPU), Whisper-small (CPU int8), dan MMS-TTS (CPU).",
    )
    parser.add_argument(
        "--output",
        default="docs/local_audit_report.md",
        help="Path file laporan Markdown output.",
    )
    args = parser.parse_args()

    print("[AUDIT] Mengumpulkan informasi sistem dan paket...")
    sys_info = get_system_info()
    cuda_info = check_cuda_and_smoke_test()
    packages = collect_packages()

    benchmarks: list[dict[str, Any]] = []
    if args.benchmark_models:
        print("[BENCH 1/3] Menguji YOLOv8n pada GPU CUDA...")
        benchmarks.append(benchmark_yolo())
        print(f"  -> {benchmarks[-1]['status']}: {benchmarks[-1]['note']}")

        print("[BENCH 2/3] Menguji faster-whisper (small multilingual) pada CPU int8...")
        benchmarks.append(benchmark_whisper())
        print(f"  -> {benchmarks[-1]['status']}: {benchmarks[-1]['note']}")

        print("[BENCH 3/3] Menguji facebook/mms-tts-ind pada CPU...")
        benchmarks.append(benchmark_mms_tts())
        print(f"  -> {benchmarks[-1]['status']}: {benchmarks[-1]['note']}")

    report_md = render_markdown(sys_info, cuda_info, packages, benchmarks)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_md, encoding="utf-8")
    print(f"[DONE] Laporan audit tersimpan di: {output_path.resolve()}")

    cuda_ok = bool(cuda_info["cuda_available"] and cuda_info["smoke_test_passed"])
    models_ok = (not args.benchmark_models) or all(b["status"] == "PASS" for b in benchmarks)
    if cuda_ok and models_ok:
        print("[PASS] Semua pemeriksaan Tahap 0 LULUS.")
        return 0

    print("[FAIL] Ada pemeriksaan Tahap 0 yang belum lulus. Periksa laporan di atas.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
