"""YOLO-based vehicle, pedestrian, and road obstacle detector with OpenCV support."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .config import (
    ALL_TARGET_CLASSES,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IMG_SIZE,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_YOLO_MODEL,
    MODELS_DIR,
    OBSTACLE_CLASSES,
    PEDESTRIAN_CLASSES,
    VEHICLE_CLASSES,
)
from .tracker import Detection


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


class ObjectDetector:
    """Pretrained YOLO detector for vehicles, pedestrians, and road obstacles."""

    def __init__(
        self,
        model_name: str = DEFAULT_YOLO_MODEL,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        img_size: int = DEFAULT_IMG_SIZE,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / model_name
        load_ref = str(model_path) if model_path.exists() else model_name
        self.model = YOLO(load_ref)
        # Persist downloaded weights inside models/ if downloaded to CWD
        cwd_model = Path(model_name)
        if not model_path.exists() and cwd_model.exists():
            cwd_model.replace(model_path)

    @staticmethod
    def _categorize(class_id: int) -> str:
        if class_id in PEDESTRIAN_CLASSES:
            return "pedestrian"
        if class_id in VEHICLE_CLASSES:
            return "vehicle"
        if class_id in OBSTACLE_CLASSES:
            return "obstacle"
        return "obstacle"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run YOLO inference on a single BGR frame and return filtered detections."""
        h, w = frame.shape[:2]
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            device=self.device,
            classes=list(ALL_TARGET_CLASSES.keys()),
            verbose=False,
        )

        raw_dets: List[Detection] = []
        if not results:
            return raw_dets

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return raw_dets

        for box in boxes:
            cls_id = int(box.cls[0])
            if cls_id not in ALL_TARGET_CLASSES:
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 1, min(w, x2))
            y2 = max(y1 + 1, min(h, y2))

            bw = x2 - x1
            bh = y2 - y1
            if bw < 8 or bh < 8:
                continue
            # Filter improbable high-sky/storefront signboard false positives unless high confidence
            if y2 < int(0.14 * h) and conf < 0.55:
                continue
            if (
                cls_id in (5, 7)
                and y2 < int(0.28 * h)
                and (x1 > int(0.70 * w) or x2 < int(0.30 * w))
                and conf < 0.52
            ):
                continue

            class_name = ALL_TARGET_CLASSES[cls_id]
            category = self._categorize(cls_id)
            raw_dets.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    class_name=class_name,
                    category=category,
                    confidence=conf,
                    raw_class_id=cls_id,
                )
            )

        # Class-agnostic NMS to remove duplicate multi-label predictions on the same vehicle
        raw_dets.sort(key=lambda d: d.confidence, reverse=True)
        kept: List[Detection] = []
        for det in raw_dets:
            if all(_iou(det.bbox, k.bbox) < 0.55 for k in kept):
                kept.append(det)
        return kept

    @staticmethod
    def detect_road_hazards(
        frame: np.ndarray,
        road_mask: np.ndarray,
        existing_dets: List[Detection],
    ) -> List[Detection]:
        """Detect enclosed surface anomalies (potholes/puddles) strictly inside the road mask.

        Uses local gradient/texture + contrast relative to the median road surface,
        excluding detected vehicle/pedestrian bounding boxes to avoid false positives.
        """
        h, w = frame.shape[:2]
        if road_mask is None or np.count_nonzero(road_mask) < 500:
            return []

        # Restrict to foreground/midground road (y in 45%..90%) where potholes are resolvable
        roi_mask = road_mask.copy()
        roi_mask[: int(0.45 * h), :] = 0
        roi_mask[int(0.90 * h) :, :] = 0

        # Erode slightly to ignore road curb boundaries
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        roi_mask = cv2.erode(roi_mask, kernel_erode)

        # Exclude existing detected object boxes (with small padding)
        for det in existing_dets:
            x1, y1, x2, y2 = det.bbox
            pad = 6
            roi_mask[
                max(0, y1 - pad) : min(h, y2 + pad),
                max(0, x1 - pad) : min(w, x2 + pad),
            ] = 0

        if np.count_nonzero(roi_mask) < 400:
            return []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Local texture & edge roughness inside road
        lap = np.abs(cv2.Laplacian(blur, cv2.CV_32F, ksize=3))
        lap_smooth = cv2.boxFilter(lap, -1, (15, 15))

        road_vals = lap_smooth[roi_mask > 0]
        road_gray_vals = gray[roi_mask > 0]
        if road_vals.size < 100:
            return []
        med_tex = float(np.median(road_vals))
        mad_tex = float(np.median(np.abs(road_vals - med_tex))) + 1e-3
        med_gray = float(np.median(road_gray_vals))

        # Potholes/ruts have significantly higher local roughness than smooth road
        anomaly = (lap_smooth > max(med_tex + 5.5 * mad_tex, 18.0)) & (roi_mask > 0)
        anomaly_u8 = anomaly.astype(np.uint8) * 255
        anomaly_u8 = cv2.morphologyEx(
            anomaly_u8,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        )
        anomaly_u8 = cv2.morphologyEx(
            anomaly_u8,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )

        contours, _ = cv2.findContours(anomaly_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hazards: List[Detection] = []
        min_area = 0.0022 * w * h
        max_area = 0.045 * w * h
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(1.0, float(bh))
            if aspect > 5.0 or aspect < 0.25:
                continue
            # Reject bright uniform objects (e.g., white car roofs missed by detector)
            patch_gray = gray[y : y + bh, x : x + bw]
            if float(np.mean(patch_gray)) > med_gray + 38.0:
                continue
            # Confidence proportional to texture z-score
            patch_tex = float(np.mean(lap_smooth[y : y + bh, x : x + bw]))
            z = (patch_tex - med_tex) / mad_tex
            conf = float(np.clip(0.35 + 0.04 * (z - 5.0), 0.35, 0.82))
            hazards.append(
                Detection(
                    bbox=(x, y, x + bw, y + bh),
                    class_name="Road Hazard",
                    category="obstacle",
                    confidence=conf,
                    raw_class_id=-2,
                )
            )
            if len(hazards) >= 4:
                break
        return hazards
