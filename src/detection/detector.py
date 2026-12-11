"""Wrapper YOLOv8n ObjectDetector untuk ObjectGuide AI (auto fine-tuned / COCO baseline)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CLASSES_YAML = PROJECT_ROOT / "configs" / "classes.yaml"
DEFAULT_MODEL_YAML = PROJECT_ROOT / "configs" / "model_config.yaml"


@dataclass
class DetectedObject:
    """Representasi satu objek terdeteksi dengan koordinat & rasio 2D."""

    class_id: int
    class_name: str
    name_id: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    image_width: int
    image_height: int

    @property
    def center_x_ratio(self) -> float:
        x1, _, x2, _ = self.bbox_xyxy
        if self.image_width <= 0:
            return 0.5
        return max(0.0, min(1.0, ((x1 + x2) / 2.0) / float(self.image_width)))

    @property
    def center_y_ratio(self) -> float:
        _, y1, _, y2 = self.bbox_xyxy
        if self.image_height <= 0:
            return 0.5
        return max(0.0, min(1.0, ((y1 + y2) / 2.0) / float(self.image_height)))

    @property
    def area_ratio(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        denom = float(self.image_width * self.image_height)
        if denom <= 0:
            return 0.0
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        return max(0.0, min(1.0, area / denom))


@dataclass
class DetectionResult:
    """Hasil lengkap satu kali deteksi gambar."""

    objects: list[DetectedObject]
    inference_ms: float
    model_name: str
    device: str
    annotated_rgb: np.ndarray | None = None


class ObjectDetector:
    """Detektor YOLOv8n dengan fallback otomatis antara best.pt (fine-tuned) dan yolov8n.pt (COCO)."""

    def __init__(
        self,
        classes_yaml: Path | str = DEFAULT_CLASSES_YAML,
        model_yaml: Path | str = DEFAULT_MODEL_YAML,
        weights_override: str | Path | None = None,
        lazy_load: bool = False,
    ) -> None:
        self.classes_cfg = yaml.safe_load(Path(classes_yaml).read_text(encoding="utf-8"))
        self.model_cfg = yaml.safe_load(Path(model_yaml).read_text(encoding="utf-8"))
        det_cfg = self.model_cfg["detection"]

        self.id_to_meta: dict[int, dict[str, Any]] = {
            int(c["id"]): c for c in self.classes_cfg["classes"]
        }
        self.coco_to_meta: dict[int, dict[str, Any]] = {
            int(c["coco_id"]): c for c in self.classes_cfg["classes"]
        }
        self.target_coco_ids: list[int] = sorted(self.coco_to_meta.keys())

        self.conf_threshold: float = float(det_cfg.get("conf_threshold", 0.25))
        self.iou_threshold: float = float(det_cfg.get("iou_threshold", 0.45))
        self.imgsz: int = int(det_cfg.get("imgsz", 640))
        self.max_det: int = int(det_cfg.get("max_det", 50))
        self.prefer_cuda: bool = det_cfg.get("device", "cuda") == "cuda"

        if weights_override is not None:
            self.weights_path = Path(weights_override)
            self.is_finetuned = self.weights_path.name != Path(det_cfg["base_weights"]).name
        else:
            ft_path = PROJECT_ROOT / det_cfg["finetuned_weights"]
            if ft_path.exists():
                self.weights_path = ft_path
                self.is_finetuned = True
            else:
                self.weights_path = Path(det_cfg["base_weights"])
                self.is_finetuned = False

        self.model: Any = None
        self.device: str = "cpu"
        if not lazy_load:
            self.load()

    def load(self) -> None:
        """Muat bobot YOLOv8n ke GPU CUDA (atau CPU jika CUDA tidak tersedia)."""
        import torch
        from ultralytics import YOLO

        self.device = "cuda:0" if (self.prefer_cuda and torch.cuda.is_available()) else "cpu"
        self.model = YOLO(str(self.weights_path))
        self.model.to(self.device)

    @staticmethod
    def _to_rgb_array(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
        if isinstance(image, (str, Path)):
            return np.array(Image.open(image).convert("RGB"))
        if isinstance(image, Image.Image):
            return np.array(image.convert("RGB"))
        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                return np.stack([image, image, image], axis=-1)
            return image[:, :, :3].copy()
        raise TypeError(f"Tipe gambar tidak didukung: {type(image)}")

    def map_raw_class_id(self, raw_cls_id: int) -> dict[str, Any] | None:
        """Petakan class ID mentah YOLO ke metadata 10 kelas target."""
        if self.is_finetuned:
            return self.id_to_meta.get(raw_cls_id)
        return self.coco_to_meta.get(raw_cls_id)

    def detect(
        self,
        image: Image.Image | np.ndarray | str | Path,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        render_annotated: bool = True,
    ) -> DetectionResult:
        """Jalankan inferensi YOLOv8n pada satu gambar dan kembalikan DetectionResult."""
        if self.model is None:
            self.load()

        rgb = self._to_rgb_array(image)
        img_h, img_w = rgb.shape[:2]
        conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        iou = self.iou_threshold if iou_threshold is None else float(iou_threshold)

        predict_kwargs: dict[str, Any] = {
            "conf": conf,
            "iou": iou,
            "imgsz": self.imgsz,
            "max_det": self.max_det,
            "device": 0 if self.device.startswith("cuda") else "cpu",
            "verbose": False,
        }
        if not self.is_finetuned:
            predict_kwargs["classes"] = self.target_coco_ids

        t0 = time.perf_counter()
        results = self.model.predict(rgb, **predict_kwargs)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        res = results[0]
        detected: list[DetectedObject] = []
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            for idx in range(len(boxes)):
                raw_cls = int(boxes.cls[idx].item())
                meta = self.map_raw_class_id(raw_cls)
                if meta is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[idx].tolist()]
                detected.append(
                    DetectedObject(
                        class_id=int(meta["id"]),
                        class_name=str(meta["name"]),
                        name_id=str(meta["name_id"]),
                        confidence=float(boxes.conf[idx].item()),
                        bbox_xyxy=(x1, y1, x2, y2),
                        image_width=img_w,
                        image_height=img_h,
                    )
                )

        # Urutkan dari confidence tertinggi
        detected.sort(key=lambda o: o.confidence, reverse=True)

        annotated_rgb = None
        if render_annotated:
            annotated_bgr = res.plot()
            annotated_rgb = annotated_bgr[:, :, ::-1].copy()

        return DetectionResult(
            objects=detected,
            inference_ms=round(infer_ms, 2),
            model_name=self.weights_path.name,
            device=self.device,
            annotated_rgb=annotated_rgb,
        )
