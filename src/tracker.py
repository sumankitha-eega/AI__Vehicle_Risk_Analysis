"""Multi-object Kalman + Hungarian tracker with velocity, heading, and road entry/exit state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import TRACK_HISTORY_LEN, TRACK_IOU_THRESHOLD, TRACK_MAX_AGE, TRACK_MIN_HITS


@dataclass
class Detection:
    """Single-frame object detection output."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    class_name: str
    category: str  # "vehicle", "pedestrian", "obstacle"
    confidence: float
    raw_class_id: int = -1


@dataclass
class TrackedObject:
    """Tracked object with identity, motion kinematics, and zone metadata."""

    track_id: int
    bbox: Tuple[int, int, int, int]
    class_name: str
    category: str
    confidence: float
    center: Tuple[float, float]
    bottom_center: Tuple[float, float]
    velocity_px_s: Tuple[float, float]  # (vx, vy) in pixels/sec
    speed_px_s: float
    area_rate_per_s: float  # fractional bounding-box area change per second
    direction_label: str  # APPROACHING / RECEDING / CROSS-L / CROSS-R / STATIC
    boundary_status: str  # ENTERING / IN_ROAD / LEAVING / EDGE
    age_frames: int
    hits: int
    zone: str = "OFF-ROAD"
    history: List[Tuple[float, float]] = field(default_factory=list)
    is_ego: bool = False          # set by EgoManager (identity, not a confidence value)
    ego_uid: str = ""
    predicted: bool = False       # True when box is coasted during a brief detection drop


def _compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter / (area_a + area_b - inter))


class _KalmanTrack:
    """Internal constant-velocity 2D box tracker in [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, track_id: int, det: Detection, fps: float) -> None:
        self.track_id = track_id
        self.class_name = det.class_name
        self.category = det.category
        self.confidence = det.confidence
        self.fps = max(1.0, fps)

        x1, y1, x2, y2 = det.bbox
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        w = max(4.0, float(x2 - x1))
        h = max(4.0, float(y2 - y1))

        self.state = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 25.0, 25.0, 100.0, 100.0, 40.0, 40.0])
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0  # per-frame velocity step
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = self.H[3, 3] = 1.0
        self.Q = np.diag([2.0, 2.0, 2.0, 2.0, 4.0, 4.0, 1.5, 1.5])
        self.R = np.diag([10.0, 10.0, 14.0, 14.0])

        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.history: Deque[Tuple[float, float]] = deque(maxlen=TRACK_HISTORY_LEN)
        self.history.append((cx, cy))
        self.area_history: Deque[float] = deque(maxlen=10)
        self.area_history.append(w * h)
        self.class_votes: Dict[str, float] = {det.class_name: det.confidence}
        self.prev_in_road: Optional[bool] = None

    def predict(self) -> np.ndarray:
        self.state = self.F @ self.state
        self.state[2] = max(4.0, self.state[2])
        self.state[3] = max(4.0, self.state[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return self.bbox_array()

    def update(self, det: Detection) -> None:
        x1, y1, x2, y2 = det.bbox
        z = np.array(
            [0.5 * (x1 + x2), 0.5 * (y1 + y2), max(4.0, float(x2 - x1)), max(4.0, float(y2 - y1))],
            dtype=np.float64,
        )
        y = z - (self.H @ self.state)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.state[2] = max(4.0, self.state[2])
        self.state[3] = max(4.0, self.state[3])
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        self.time_since_update = 0
        self.hits += 1
        self.confidence = 0.6 * det.confidence + 0.4 * self.confidence

        # Smooth class label via confidence-weighted votes
        self.class_votes[det.class_name] = self.class_votes.get(det.class_name, 0.0) + det.confidence
        best_cls = max(self.class_votes.items(), key=lambda kv: kv[1])[0]
        if best_cls == det.class_name:
            self.category = det.category
        self.class_name = best_cls

        self.history.append((float(self.state[0]), float(self.state[1])))
        self.area_history.append(float(self.state[2] * self.state[3]))

    def bbox_array(self) -> np.ndarray:
        cx, cy, w, h = self.state[:4]
        return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)

    def to_tracked_object(self, frame_w: int, frame_h: int) -> TrackedObject:
        box = self.bbox_array()
        x1 = int(max(0, min(frame_w - 1, round(box[0]))))
        y1 = int(max(0, min(frame_h - 1, round(box[1]))))
        x2 = int(max(x1 + 1, min(frame_w, round(box[2]))))
        y2 = int(max(y1 + 1, min(frame_h, round(box[3]))))

        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        vx_px_s = float(self.state[4]) * self.fps
        vy_px_s = float(self.state[5]) * self.fps
        speed_px_s = float(np.hypot(vx_px_s, vy_px_s))

        # Relative bounding-box expansion rate per second
        area_rate = 0.0
        if len(self.area_history) >= 4:
            a_old = max(1.0, self.area_history[0])
            a_now = self.area_history[-1]
            dt = (len(self.area_history) - 1) / self.fps
            if dt > 0:
                area_rate = float((a_now - a_old) / (a_old * dt))

        # Direction classification using pixel velocity & optical expansion
        if speed_px_s < 12.0 and abs(area_rate) < 0.15:
            direction_label = "STATIC"
        elif abs(vy_px_s) >= abs(vx_px_s) * 0.8:
            if vy_px_s > 14.0 or area_rate > 0.20:
                direction_label = "APPROACHING"
            elif vy_px_s < -14.0 or area_rate < -0.20:
                direction_label = "RECEDING"
            else:
                direction_label = "MOVING"
        else:
            direction_label = "CROSS-R" if vx_px_s > 0 else "CROSS-L"

        # Entry / Exit status relative to visible frame edges
        margin_x = 0.05 * frame_w
        margin_y = 0.05 * frame_h
        near_edge = (
            x1 <= margin_x
            or x2 >= frame_w - margin_x
            or y1 <= margin_y
            or y2 >= frame_h - margin_y
        )
        if near_edge:
            if self.hits <= 6:
                boundary_status = "ENTERING"
            else:
                # Moving outward toward nearest border?
                moving_out = (
                    (x1 <= margin_x and vx_px_s < -5.0)
                    or (x2 >= frame_w - margin_x and vx_px_s > 5.0)
                    or (y2 >= frame_h - margin_y and vy_px_s > 5.0)
                    or (y1 <= margin_y and vy_px_s < -5.0)
                )
                boundary_status = "LEAVING" if moving_out else "EDGE"
        else:
            boundary_status = "IN_ROAD"

        return TrackedObject(
            track_id=self.track_id,
            bbox=(x1, y1, x2, y2),
            class_name=self.class_name,
            category=self.category,
            confidence=float(self.confidence),
            center=(cx, cy),
            bottom_center=(cx, float(y2)),
            velocity_px_s=(vx_px_s, vy_px_s),
            speed_px_s=speed_px_s,
            area_rate_per_s=area_rate,
            direction_label=direction_label,
            boundary_status=boundary_status,
            age_frames=self.age,
            hits=self.hits,
            history=list(self.history),
        )


class MultiObjectTracker:
    """Frame-to-frame Kalman + Hungarian multi-object tracker."""

    def __init__(
        self,
        fps: float = 30.0,
        max_age: int = TRACK_MAX_AGE,
        min_hits: int = TRACK_MIN_HITS,
        iou_threshold: float = TRACK_IOU_THRESHOLD,
    ) -> None:
        self.fps = fps
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self._next_id = 1
        self._tracks: List[_KalmanTrack] = []

    def reset(self) -> None:
        """Clear active tracks (called on scene cuts)."""
        self._tracks.clear()

    def update(
        self, detections: List[Detection], frame_w: int, frame_h: int
    ) -> List[TrackedObject]:
        """Predict existing tracks, match new detections, and return active tracked objects."""
        predicted_boxes: List[np.ndarray] = [trk.predict() for trk in self._tracks]

        matched_trk_indices = set()
        matched_det_indices = set()

        if self._tracks and detections:
            cost_matrix = np.full((len(self._tracks), len(detections)), 1e6, dtype=np.float64)
            diag_norm = max(1.0, float(np.hypot(frame_w, frame_h)))

            for t_idx, trk in enumerate(self._tracks):
                t_box = predicted_boxes[t_idx]
                t_cx = 0.5 * (t_box[0] + t_box[2])
                t_cy = 0.5 * (t_box[1] + t_box[3])
                for d_idx, det in enumerate(detections):
                    d_box = np.array(det.bbox, dtype=np.float64)
                    iou = _compute_iou(t_box, d_box)
                    d_cx = 0.5 * (d_box[0] + d_box[2])
                    d_cy = 0.5 * (d_box[1] + d_box[3])
                    dist_norm = np.hypot(t_cx - d_cx, t_cy - d_cy) / diag_norm
                    # Allow soft center-distance match when fast motion reduces IoU slightly
                    if iou >= self.iou_threshold or dist_norm <= 0.045:
                        cat_penalty = 0.0 if trk.category == det.category else 0.35
                        cost_matrix[t_idx, d_idx] = (1.0 - iou) + 1.5 * dist_norm + cat_penalty

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 1.25:
                    self._tracks[r].update(detections[c])
                    matched_trk_indices.add(r)
                    matched_det_indices.add(c)

        # Spawn new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_det_indices:
                self._tracks.append(_KalmanTrack(self._next_id, det, self.fps))
                self._next_id += 1

        # Prune stale tracks
        self._tracks = [
            trk for trk in self._tracks if trk.time_since_update <= self.max_age
        ]

        # Return tracks updated in current frame (or briefly coasting <= 2 frames)
        results: List[TrackedObject] = []
        for trk in self._tracks:
            if trk.time_since_update <= 1 and (trk.hits >= self.min_hits or trk.age <= 2):
                results.append(trk.to_tracked_object(frame_w, frame_h))
        return results
