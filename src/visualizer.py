"""Professional autonomous-driving HUD overlay renderer for video frames."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from .config import (
    CLASS_COLORS_BGR,
    EGO_COLOR_BGR,
    RISK_LOW_MAX,
    RISK_MEDIUM_MAX,
    ZONE_BORDER_THICKNESS,
    ZONE_COLORS_BGR,
    ZONE_FILL_ALPHA,
    ZONE_NAMES,
)
from .risk_engine import RiskAssessment
from .road_segmenter import RoadZones
from .tracker import TrackedObject


def _risk_color(score: int) -> Tuple[int, int, int]:
    if score < RISK_LOW_MAX:
        return (70, 220, 80)   # Green
    if score < RISK_MEDIUM_MAX:
        return (0, 215, 255)   # Yellow/Amber
    return (55, 65, 255)       # Red


def _level_color(level: str) -> Tuple[int, int, int]:
    if level == "LOW":
        return (70, 220, 80)
    if level == "MODERATE":
        return (0, 215, 255)
    if level == "HIGH":
        return (0, 125, 255)
    return (55, 65, 255)


def _blend_rect(
    frame: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float,
) -> None:
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(frame.shape[1], pt2[0]), min(frame.shape[0], pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    rect = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(rect, alpha, roi, 1.0 - alpha, 0.0, roi)


def _even(v: int) -> int:
    return v + (v % 2)


class VideoOverlayRenderer:
    """Layout: title bar (top) | original video + right info panel | recommendation banner (bottom).

    The original frame is copied unmodified into the video area at native resolution;
    zones and boxes are drawn on that area only, the info panel sits BESIDE the video so
    it never hides part of the road.
    """

    FONT = cv2.FONT_HERSHEY_SIMPLEX

    def __init__(self, frame_w: int, frame_h: int) -> None:
        self.fw, self.fh = frame_w, frame_h
        self.scale = max(0.75, min(1.8, frame_w / 848.0))
        s = self.scale
        self.top_h = int(round(34 * s))
        self.bot_h = int(round(54 * s))
        self.panel_w = int(round(250 * s))
        self.out_w = _even(frame_w + self.panel_w)
        self.out_h = _even(frame_h + self.top_h + self.bot_h)

    # ------------------------------------------------------------------ main
    def render(
        self,
        frame: np.ndarray,
        road_zones: RoadZones,
        tracks: List[TrackedObject],
        risk: RiskAssessment,
        frame_idx: int,
        fps: float,
    ) -> np.ndarray:
        s, font = self.scale, self.FONT
        canvas = np.full((self.out_h, self.out_w, 3), (16, 20, 28), dtype=np.uint8)
        canvas[self.top_h: self.top_h + self.fh, : self.fw] = frame
        vid = canvas[self.top_h: self.top_h + self.fh, : self.fw]  # writable view
        h, w = self.fh, self.fw

        # 1. Fixed road zones
        ov = vid.copy()
        for z in ZONE_NAMES:
            cv2.fillPoly(ov, [road_zones.polygons[z]], ZONE_COLORS_BGR[z])
        cv2.addWeighted(ov, ZONE_FILL_ALPHA, vid, 1.0 - ZONE_FILL_ALPHA, 0.0, vid)
        for arr, col in (
            (road_zones.x_left, ZONE_COLORS_BGR["LEFT"]),
            (road_zones.x_div1, ZONE_COLORS_BGR["CENTER"]),
            (road_zones.x_div2, ZONE_COLORS_BGR["CENTER"]),
            (road_zones.x_right, ZONE_COLORS_BGR["RIGHT"]),
        ):
            # Straight line between first and last point of the (already straight) edge
            p0 = (int(round(arr[0])), int(round(road_zones.y_vals[0])))
            p1 = (int(round(arr[-1])), int(round(road_zones.y_vals[-1])))
            cv2.line(vid, p0, p1, col, ZONE_BORDER_THICKNESS, cv2.LINE_AA)

        # Zone name tags at fixed positions (bottom of the zone area)
        ly = int(road_zones.y_bot - 12 * s)
        b = road_zones.boundaries_at_y(ly)
        if b is not None:
            xl, d1, d2, xr = b
            for name, cx in (("LEFT", 0.5 * (xl + d1)), ("CENTER", 0.5 * (d1 + d2)), ("RIGHT", 0.5 * (d2 + xr))):
                (tw, th), _ = cv2.getTextSize(name, font, 0.5 * s, 1)
                tx = int(np.clip(cx - tw / 2, 4, w - tw - 4))
                _blend_rect(vid, (tx - 4, ly - th - 4), (tx + tw + 4, ly + 5), (15, 18, 24), 0.65)
                cv2.putText(vid, name, (tx, ly), font, 0.5 * s, ZONE_COLORS_BGR[name], 1, cv2.LINE_AA)

        # 2. Objects (ego last so it is on top)
        for trk in sorted(tracks, key=lambda t: t.is_ego):
            self._draw_object(vid, trk, w, h)

        # 3. Title bar
        _blend_rect(canvas, (0, 0), (self.out_w, self.top_h), (14, 18, 26), 1.0)
        cv2.line(canvas, (0, self.top_h), (self.out_w, self.top_h), (65, 165, 245), 2)
        cv2.putText(canvas, "AI AUTONOMOUS VEHICLE RISK ANALYSIS", (int(12 * s), int(23 * s)),
                    font, 0.62 * s, (245, 248, 255), 2, cv2.LINE_AA)
        meta = f"SINGLE-CAMERA VIEW (visible area only) | frame {frame_idx + 1} | {fps:.0f} FPS"
        (mw, _), _ = cv2.getTextSize(meta, font, 0.36 * s, 1)
        cv2.putText(canvas, meta, (self.out_w - mw - int(10 * s), int(21 * s)), font, 0.36 * s,
                    (170, 210, 245), 1, cv2.LINE_AA)

        # 4. Right information panel (beside the video)
        self._draw_panel(canvas, risk)

        # 5. Bottom recommendation banner
        self._draw_banner(canvas, risk)
        return canvas

    # --------------------------------------------------------------- objects
    def _draw_object(self, vid: np.ndarray, trk: TrackedObject, w: int, h: int) -> None:
        s, font = self.scale, self.FONT
        x1, y1, x2, y2 = trk.bbox
        z = {"LEFT": "L", "CENTER": "C", "RIGHT": "R"}.get(trk.zone, "OUT")
        if trk.is_ego:
            col = EGO_COLOR_BGR
            _blend_rect(vid, (x1, y1), (x2, y2), col, 0.18)
            cv2.rectangle(vid, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(vid, (x1, y1), (x2, y2), col, 4, cv2.LINE_AA)
            label = "EGO AUTONOMOUS VEHICLE"
            sub = f"{trk.ego_uid or 'EGO-1'} [{z}]" + (" (predicted)" if trk.predicted else "")
            fs = 0.5 * s
            (tw, th), _ = cv2.getTextSize(label, font, fs, 2)
            lx = int(np.clip(x1, 2, max(2, w - tw - 10)))
            ly = y1 - int(8 * s)
            if ly - th - 6 < 0:
                ly = y2 + th + int(14 * s)
            cv2.rectangle(vid, (lx - 3, ly - th - 5), (lx + tw + 5, ly + 5), col, -1)
            cv2.putText(vid, label, (lx, ly), font, fs, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vid, sub, (lx, min(h - 4, ly + int(16 * s))), font, 0.38 * s, (255, 255, 255), 1, cv2.LINE_AA)
            return

        col = CLASS_COLORS_BGR.get(trk.class_name, (0, 215, 255))
        if len(trk.history) >= 2:
            pts = np.array(trk.history[-10:], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(vid, [pts], False, col, 1, cv2.LINE_AA)
        cv2.rectangle(vid, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        label = f"#{trk.track_id} {trk.class_name} {trk.confidence:.2f} [{z}]"
        fs = 0.38 * s
        (tw, th), _ = cv2.getTextSize(label, font, fs, 1)
        lx = max(2, min(w - tw - 6, x1))
        ly = y1 - 4
        if ly - th - 4 < 0:
            ly = min(h - 4, y2 + th + 6)
        _blend_rect(vid, (lx - 2, ly - th - 4), (lx + tw + 4, ly + 3), (12, 15, 22), 0.72)
        cv2.putText(vid, label, (lx, ly), font, fs, col, 1, cv2.LINE_AA)

    # ----------------------------------------------------------------- panel
    def _draw_panel(self, canvas: np.ndarray, risk: RiskAssessment) -> None:
        s, font = self.scale, self.FONT
        x0 = self.fw
        y0, y1 = self.top_h, self.top_h + self.fh
        cv2.rectangle(canvas, (x0, y0), (self.out_w - 1, y1), (22, 27, 38), -1)
        cv2.line(canvas, (x0, y0), (x0, y1), (75, 125, 185), 1)
        px = x0 + int(12 * s)
        pw = self.panel_w - int(24 * s)
        cy = y0 + int(22 * s)

        def title(txt: str) -> None:
            nonlocal cy
            cv2.putText(canvas, txt, (px, cy), font, 0.5 * s, (140, 210, 255), 1, cv2.LINE_AA)
            cy += int(8 * s)
            cv2.line(canvas, (px, cy), (px + pw, cy), (65, 85, 115), 1)
            cy += int(20 * s)

        title("ZONE RISK ANALYSIS")
        bar_h = int(10 * s)
        for z in ZONE_NAMES:
            sc = risk.zone_scores[z]
            cv2.putText(canvas, f"{z} RISK SCORE: {sc}%", (px, cy), font, 0.46 * s,
                        ZONE_COLORS_BGR[z], 1, cv2.LINE_AA)
            cy += int(7 * s)
            cv2.rectangle(canvas, (px, cy), (px + pw, cy + bar_h), (42, 48, 60), -1)
            fw_ = int(round(pw * sc / 100.0))
            if fw_ > 0:
                cv2.rectangle(canvas, (px, cy), (px + fw_, cy + bar_h), _risk_color(sc), -1)
            cv2.rectangle(canvas, (px, cy), (px + pw, cy + bar_h), (90, 100, 120), 1)
            cy += bar_h + int(20 * s)

        cy += int(2 * s)
        title("OBJECT INFORMATION")
        ego_col = EGO_COLOR_BGR if risk.ego_status == "TRACKING" else (150, 160, 175)
        rows = [
            (f"Ego vehicle: {risk.ego_status}", ego_col),
            (f"Ego zone: {risk.ego_zone}", (225, 235, 245)),
            (f"Surrounding vehicles: {risk.total_vehicles}", (225, 235, 245)),
            (f"Pedestrians: {risk.total_pedestrians}", (225, 235, 245)),
            (f"Obstacles: {risk.total_obstacles}", (225, 235, 245)),
            (f"Collision indicators: {risk.collision_warnings}", (225, 235, 245)),
        ]
        for txt, col in rows:
            cv2.putText(canvas, txt, (px, cy), font, 0.42 * s, col, 1, cv2.LINE_AA)
            cy += int(20 * s)
        cy += int(4 * s)
        cv2.putText(canvas, f"Overall risk: {risk.overall_risk_level}", (px, cy), font, 0.5 * s,
                    _level_color(risk.overall_risk_level), 2, cv2.LINE_AA)
        cy += int(22 * s)
        cv2.putText(canvas, f"Zone obj  L:{risk.zone_counts['LEFT']}  C:{risk.zone_counts['CENTER']}  R:{risk.zone_counts['RIGHT']}",
                    (px, cy), font, 0.38 * s, (185, 200, 215), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Heuristic index - not a", (px, y1 - int(22 * s)), font, 0.34 * s, (145, 160, 178), 1, cv2.LINE_AA)
        cv2.putText(canvas, "calibrated collision probability", (px, y1 - int(8 * s)), font, 0.34 * s, (145, 160, 178), 1, cv2.LINE_AA)

    # ---------------------------------------------------------------- banner
    def _draw_banner(self, canvas: np.ndarray, risk: RiskAssessment) -> None:
        s, font = self.scale, self.FONT
        y0 = self.top_h + self.fh
        cv2.rectangle(canvas, (0, y0), (self.out_w, self.out_h), (10, 14, 22), -1)
        if risk.suggested_zone == "NO SAFE PATH IDENTIFIED":
            col = (55, 65, 255)
            cv2.line(canvas, (0, y0), (self.out_w, y0), col, 2)
            txt = "NO SAFE PATH IDENTIFIED"
            fs = 0.95 * s
            (tw, th), _ = cv2.getTextSize(txt, font, fs, 2)
            cv2.putText(canvas, txt, ((self.out_w - tw) // 2, y0 + (self.bot_h + th) // 2), font, fs, col, 2, cv2.LINE_AA)
            return
        green = (60, 225, 85)
        cv2.line(canvas, (0, y0), (self.out_w, y0), green, 2)
        prefix, word, fs = "SUGGESTED LOWEST-RISK PATH:  ", risk.suggested_zone, 0.9 * s
        (pw_, th), _ = cv2.getTextSize(prefix, font, fs, 2)
        (ww, _), _ = cv2.getTextSize(word, font, fs, 2)
        sx = max(10, (self.out_w - (pw_ + ww + int(40 * s))) // 2)
        ty = y0 + (self.bot_h + th) // 2
        cv2.putText(canvas, prefix, (sx, ty), font, fs, green, 2, cv2.LINE_AA)
        bx1, by1 = sx + pw_, y0 + int(8 * s)
        bx2, by2 = bx1 + ww + int(40 * s), self.out_h - int(8 * s)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), ZONE_COLORS_BGR[word], -1)
        cv2.putText(canvas, word, (bx1 + int(20 * s), ty), font, fs, (15, 15, 15), 2, cv2.LINE_AA)
