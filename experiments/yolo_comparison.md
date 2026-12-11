# Perbandingan A/B YOLOv8n — Baseline COCO vs. Fine-Tuned (Held-Out Test Set)

- **Waktu Evaluasi:** `2026-12-11 02:33:39`
- **Dataset Test:** `C:\Users\Eizkt\OneDrive\Documents\MK Semester 6\MK Machine Learning AI\TugasBesar\ObjectGuide-AI\data\processed\openimages_yolo\dataset.yaml`

| Model | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Pretrained YOLOv8n (COCO, 10 kelas target) | 0.3594 | 0.4447 | 0.4274 | 0.3444 |
| Fine-Tuned YOLOv8n (`models/detection/best.pt`) | 0.5540 | 0.5407 | 0.5212 | 0.3918 |

## Rekomendasi Objektif

Gunakan **Fine-Tuned YOLOv8n (`models/detection/best.pt`)** karena mAP50-95 pada held-out test set sama atau lebih tinggi dibanding Baseline COCO.
