"""Explainable zone-wise heuristic risk analysis engine (0-100 scale)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .config import (
    CLASS_RISK_WEIGHTS,
    HIGH_RISK_DIFF_MARGIN,
    NO_SAFE_PATH_THRESHOLD,
    RISK_LOW_MAX,
    RISK_MEDIUM_MAX,
    ZONE_NAMES,
)
from .road_segmenter import RoadZones
from .tracker import TrackedObject


@dataclass
class RiskAssessment:
    """Frame-level zone-wise risk analysis output."""

    zone_scores: Dict[str, int]        # LEFT, CENTER, RIGHT -> 0..100
    zone_counts: Dict[str, int]        # object count per zone
    suggested_zone: str                # "LEFT", "CENTER", "RIGHT", or "NO SAFE PATH IDENTIFIED"
    overall_risk_level: str            # "LOW", "MODERATE", "HIGH", "CRITICAL"
    total_vehicles: int
    total_pedestrians: int
    total_obstacles: int
    collision_warnings: int
    camera_scope_label: str            # Honest FOV indicator (single-camera vs 360)
    explanation: str                   # Brief explainable driver of current assessment
    ego_status: str = "NOT IDENTIFIED"
    ego_zone: str = "-"


class RiskAnalysisEngine:
    """Calculates explainable 0-100 heuristic risk scores per road zone.

    Note: Scores are heuristic situational risk indices derived from visible
    detections, road geometry, and pixel-space kinematics—not calibrated
    collision probabilities.
    """

    def __init__(self, ema_alpha: float = 0.28) -> None:
        self.ema_alpha = ema_alpha
        self._ema_scores: Optional[Dict[str, float]] = None
        self._prev_suggested: Optional[str] = None

    def reset(self) -> None:
        """Reset temporal smoothing on scene cuts."""
        self._ema_scores = None
        self._prev_suggested = None

    def evaluate(
        self,
        tracks: List[TrackedObject],
        road_zones: RoadZones,
        frame_w: int,
        frame_h: int,
        ego: Optional[TrackedObject] = None,
        ego_status: str = "NOT IDENTIFIED",
    ) -> RiskAssessment:
        raw_load: Dict[str, float] = {z: 0.0 for z in ZONE_NAMES}
        zone_counts: Dict[str, int] = {z: 0 for z in ZONE_NAMES}

        total_vehicles = 0
        total_pedestrians = 0
        total_obstacles = 0
        collision_warnings = 0

        y_span = max(1.0, float(road_zones.y_bot - road_zones.y_top))
        frame_area = max(1.0, float(frame_w * frame_h))

        ego_zone = "-"
        if ego is not None:
            ego.zone = road_zones.assign_zone(ego.bbox)
            ego_zone = ego.zone
            ex1, ey1, ex2, ey2 = ego.bbox
            ego_w = max(1.0, float(ex2 - ex1))
            ego_h = max(1.0, float(ey2 - ey1))
            ego_bx, ego_by = 0.5 * (ex1 + ex2), float(ey2)

        for trk in tracks:
            # Assign zone on the tracked object
            trk.zone = road_zones.assign_zone(trk.bbox)
            if trk.is_ego:
                continue  # the ego vehicle is the reference, never a risk source

            if trk.category == "vehicle":
                total_vehicles += 1
            elif trk.category == "pedestrian":
                total_pedestrians += 1
            else:
                total_obstacles += 1

            base_w = CLASS_RISK_WEIGHTS.get(trk.class_name, 20.0)
            x1, y1, x2, y2 = trk.bbox
            box_area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
            bx, by = trk.bottom_center

            # Depth proxy: objects lower in the road corridor are closer to the ego/camera bottom
            rel_y = float(np.clip((by - road_zones.y_top) / y_span, 0.0, 1.15))
            depth_factor = 0.40 + 0.95 * (rel_y ** 1.30)
            size_factor = float(np.clip(0.85 + 3.0 * np.sqrt(box_area_ratio), 0.80, 1.65))

            # Motion & collision-indicator factor
            motion_factor = 1.0
            is_collision_indicator = False
            if trk.class_name == "Road Hazard":
                # Surface hazards (potholes/ruts) are physically stationary relative to the road
                motion_factor += 0.12
            elif trk.direction_label == "APPROACHING":
                motion_factor += 0.40
                if rel_y > 0.45:
                    is_collision_indicator = True
            elif trk.direction_label in ("CROSS-L", "CROSS-R"):
                motion_factor += 0.25
                if rel_y > 0.50:
                    is_collision_indicator = True
            elif trk.direction_label == "STATIC":
                motion_factor += 0.15
            elif trk.direction_label == "RECEDING":
                motion_factor -= 0.18

            if trk.class_name != "Road Hazard" and trk.area_rate_per_s > 0.22:
                motion_factor += min(0.40, 0.50 * trk.area_rate_per_s)
                if rel_y > 0.40:
                    is_collision_indicator = True

            if is_collision_indicator and trk.zone in ZONE_NAMES:
                collision_warnings += 1

            conf_factor = float(np.clip(0.65 + 0.35 * trk.confidence, 0.65, 1.0))

            # Ego-relative proximity: objects close to the ego car (in ego-sized units) weigh more
            prox_factor = 1.0
            if ego is not None:
                dn = float(np.hypot((bx - ego_bx) / (1.8 * ego_w), (by - ego_by) / (1.6 * ego_h)))
                prox_factor = 0.8 + 0.8 * float(np.exp(-(dn ** 2)))
                if dn < 1.0 and trk.area_rate_per_s > 0.10 and trk.zone in ZONE_NAMES:
                    if not is_collision_indicator:
                        collision_warnings += 1
                    is_collision_indicator = True
            obj_risk = base_w * depth_factor * size_factor * motion_factor * conf_factor * prox_factor

            if trk.zone in ZONE_NAMES:
                zone_counts[trk.zone] += 1
                raw_load[trk.zone] += obj_risk

                # Lateral spillover if crossing toward adjacent zone
                vx = trk.velocity_px_s[0]
                if trk.zone == "CENTER":
                    if vx < -28.0:
                        raw_load["LEFT"] += 0.22 * obj_risk
                    elif vx > 28.0:
                        raw_load["RIGHT"] += 0.22 * obj_risk
                elif trk.zone == "LEFT" and vx > 28.0:
                    raw_load["CENTER"] += 0.22 * obj_risk
                elif trk.zone == "RIGHT" and vx < -28.0:
                    raw_load["CENTER"] += 0.22 * obj_risk
            else:
                # Shoulder proximity check for OFF-ROAD pedestrians/vehicles close to road edge
                bounds = road_zones.boundaries_at_y(by)
                if bounds is not None:
                    xl, _, _, xr = bounds
                    road_w = max(1.0, xr - xl)
                    if xl - 0.10 * road_w <= bx < xl:
                        raw_load["LEFT"] += 0.12 * obj_risk
                    elif xr < bx <= xr + 0.10 * road_w:
                        raw_load["RIGHT"] += 0.12 * obj_risk

        # Convert aggregated load into bounded 0..100 heuristic scores
        uncertainty_penalty = 12.0 * max(0.0, 0.32 - road_zones.confidence) / 0.32
        current_scores: Dict[str, float] = {}
        for z in ZONE_NAMES:
            score = 100.0 * (1.0 - np.exp(-raw_load[z] / 82.0)) + uncertainty_penalty
            current_scores[z] = float(np.clip(score, 0.0, 100.0))

        # Temporal EMA smoothing to avoid flicker
        if self._ema_scores is None:
            self._ema_scores = dict(current_scores)
        else:
            for z in ZONE_NAMES:
                self._ema_scores[z] = (
                    (1.0 - self.ema_alpha) * self._ema_scores[z]
                    + self.ema_alpha * current_scores[z]
                )

        int_scores = {z: int(round(self._ema_scores[z])) for z in ZONE_NAMES}

        # Select lowest-risk candidate zone with hysteresis
        sorted_zones = sorted(ZONE_NAMES, key=lambda z: self._ema_scores[z])
        best_zone = sorted_zones[0]
        best_score = self._ema_scores[best_zone]

        if road_zones.confidence < 0.18 or best_score >= NO_SAFE_PATH_THRESHOLD:
            suggested = "NO SAFE PATH IDENTIFIED"
        else:
            if (
                self._prev_suggested in ZONE_NAMES
                and self._prev_suggested != best_zone
                and (self._ema_scores[self._prev_suggested] - best_score) < HIGH_RISK_DIFF_MARGIN
                and self._ema_scores[self._prev_suggested] < NO_SAFE_PATH_THRESHOLD
            ):
                suggested = self._prev_suggested
            else:
                suggested = best_zone

        if suggested in ZONE_NAMES:
            self._prev_suggested = suggested

        avg_risk = float(np.mean(list(self._ema_scores.values())))
        max_risk = float(np.max(list(self._ema_scores.values())))
        if suggested == "NO SAFE PATH IDENTIFIED" or max_risk >= 82.0 and best_score >= 65.0:
            overall_level = "CRITICAL"
        elif avg_risk < RISK_LOW_MAX and best_score < RISK_LOW_MAX:
            overall_level = "LOW"
        elif avg_risk < RISK_MEDIUM_MAX:
            overall_level = "MODERATE"
        else:
            overall_level = "HIGH"

        if suggested == "NO SAFE PATH IDENTIFIED":
            explanation = "All road zones show elevated risk or low road visibility"
        else:
            explanation = (
                f"{suggested} has lowest heuristic load ({int_scores[suggested]}%, "
                f"{zone_counts[suggested]} obj)"
            )

        return RiskAssessment(
            zone_scores=int_scores,
            zone_counts=zone_counts,
            suggested_zone=suggested,
            overall_risk_level=overall_level,
            total_vehicles=total_vehicles,
            total_pedestrians=total_pedestrians,
            total_obstacles=total_obstacles,
            collision_warnings=collision_warnings,
            camera_scope_label="SINGLE-CAM FOV (VISIBLE VIEW ONLY)",
            explanation=explanation,
            ego_status=ego_status,
            ego_zone=ego_zone,
        )
