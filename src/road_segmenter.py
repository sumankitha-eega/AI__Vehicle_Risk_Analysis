"""Adaptive road boundary detection and geometric LEFT / CENTER / RIGHT zone segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import ZONE_NAMES
from .tracker import Detection


@dataclass
class RoadZones:
    """Geometric three-zone representation of the visible road."""

    y_vals: np.ndarray        # (N,) y-coordinates from top to bottom
    x_left: np.ndarray        # (N,) left road boundary x
    x_div1: np.ndarray        # (N,) LEFT / CENTER divider x
    x_div2: np.ndarray        # (N,) CENTER / RIGHT divider x
    x_right: np.ndarray       # (N,) right road boundary x
    polygons: Dict[str, np.ndarray]  # Zone name -> (M, 2) int32 polygon
    road_mask: np.ndarray     # (H, W) uint8 mask (255 inside segmented road)
    confidence: float         # 0..1 segmentation confidence
    y_top: int
    y_bot: int

    def boundaries_at_y(self, y: float) -> Optional[Tuple[float, float, float, float]]:
        """Interpolate (x_left, x_div1, x_div2, x_right) at vertical coordinate y."""
        if y < self.y_top - 15 or y > self.y_bot + 15:
            return None
        yc = float(np.clip(y, self.y_vals[0], self.y_vals[-1]))
        xl = float(np.interp(yc, self.y_vals, self.x_left))
        d1 = float(np.interp(yc, self.y_vals, self.x_div1))
        d2 = float(np.interp(yc, self.y_vals, self.x_div2))
        xr = float(np.interp(yc, self.y_vals, self.x_right))
        return xl, d1, d2, xr

    def assign_zone(self, bbox: Tuple[int, int, int, int]) -> str:
        """Assign an object bbox to LEFT, CENTER, RIGHT, or OFF-ROAD using road geometry."""
        x1, y1, x2, y2 = bbox
        cx = 0.5 * (x1 + x2)
        # Ground-contact y (near bottom of bounding box)
        by = 0.88 * y2 + 0.12 * y1
        bounds = self.boundaries_at_y(by)
        if bounds is None:
            return "OFF-ROAD"

        xl, d1, d2, xr = bounds
        road_w = max(1.0, xr - xl)
        # Allow a small shoulder tolerance (6% of road width) for edge-straddling vehicles
        tol = 0.06 * road_w
        if cx < xl - tol or cx > xr + tol:
            # Check if box interior overlaps road significantly (e.g. wide vehicle near edge)
            overlap_l = max(float(x1), xl)
            overlap_r = min(float(x2), xr)
            if overlap_r - overlap_l < 0.30 * max(1.0, float(x2 - x1)):
                return "OFF-ROAD"
            cx = float(np.clip(0.5 * (overlap_l + overlap_r), xl, xr))

        if cx < d1:
            return "LEFT"
        if cx < d2:
            return "CENTER"
        return "RIGHT"


class RoadSegmenter:
    """Hybrid road detector combining semantic prior (SegFormer-b0), Lab surface similarity,
    vegetation/clutter suppression, and lane-edge boundary tracing."""

    # ADE20K class indices
    _ADE_ROAD_IDS = (6, 52, 91)         # road, path, dirt track
    _ADE_NONROAD_IDS = (1, 4, 9, 17, 25, 12)  # building, tree, grass, plant, house, person

    def __init__(self, use_semantic_prior: bool = True, prior_interval: int = 15) -> None:
        self.use_semantic_prior = use_semantic_prior
        self.prior_interval = max(1, prior_interval)
        self._seg_proc = None
        self._seg_model = None
        self._seg_available = False

        if self.use_semantic_prior:
            self._init_segformer()

        # Temporal state (reset on scene cut)
        self._ema_xl: Optional[np.ndarray] = None
        self._ema_xr: Optional[np.ndarray] = None
        self._ema_y_top: Optional[float] = None
        self._cached_road_prior: Optional[np.ndarray] = None
        self._cached_nonroad_prior: Optional[np.ndarray] = None
        self._frame_counter = 0

    def _init_segformer(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

            model_id = "nvidia/segformer-b0-finetuned-ade-512-512"
            self._seg_proc = AutoImageProcessor.from_pretrained(model_id, use_fast=False)
            self._seg_model = SegformerForSemanticSegmentation.from_pretrained(model_id)
            self._seg_model.eval()
            self._torch = torch
            self._seg_available = True
        except Exception:
            self._seg_available = False

    def reset(self) -> None:
        """Reset temporal smoothing state on scene cuts."""
        self._ema_xl = None
        self._ema_xr = None
        self._ema_y_top = None
        self._cached_road_prior = None
        self._cached_nonroad_prior = None
        self._frame_counter = 0

    def _update_semantic_prior(self, frame_bgr: np.ndarray, small_w: int, small_h: int) -> None:
        if not self._seg_available:
            return
        rgb = cv2.resize(frame_bgr, (384, 216), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        inputs = self._seg_proc(images=rgb, return_tensors="pt")
        with self._torch.no_grad():
            logits = self._seg_model(**inputs).logits  # (1, C, h, w)
            probs = self._torch.softmax(logits, dim=1)[0].cpu().numpy()

        road_p = np.zeros(probs.shape[1:], dtype=np.float32)
        for cid in self._ADE_ROAD_IDS:
            if cid < probs.shape[0]:
                road_p += probs[cid]

        nonroad_p = np.zeros(probs.shape[1:], dtype=np.float32)
        for cid in self._ADE_NONROAD_IDS:
            if cid < probs.shape[0]:
                nonroad_p += probs[cid]

        self._cached_road_prior = cv2.resize(
            road_p, (small_w, small_h), interpolation=cv2.INTER_LINEAR
        )
        self._cached_nonroad_prior = cv2.resize(
            nonroad_p, (small_w, small_h), interpolation=cv2.INTER_LINEAR
        )

    def segment(
        self,
        frame_bgr: np.ndarray,
        detections: Optional[List[Detection]] = None,
        force_prior_refresh: bool = False,
    ) -> RoadZones:
        """Estimate visible road boundaries and divide into LEFT, CENTER, RIGHT zones."""
        h, w = frame_bgr.shape[:2]
        sw, sh = 212, 120
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

        if self._seg_available and (
            force_prior_refresh
            or self._cached_road_prior is None
            or (self._frame_counter % self.prior_interval == 0)
        ):
            self._update_semantic_prior(frame_bgr, sw, sh)
        self._frame_counter += 1

        # 1. Vegetation & sky/non-road color cues
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        b_ch, g_ch, r_ch = cv2.split(small.astype(np.float32))
        exg = 2.0 * g_ch - r_ch - b_ch
        veg_mask = ((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 25)) | (exg > 24.0)
        veg_f = cv2.GaussianBlur(veg_mask.astype(np.float32), (5, 5), 0)

        # 2. Local texture/clutter energy (stalls, trees, rocky slopes)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)
        clutter = cv2.boxFilter(grad_mag, -1, (11, 11))
        clutter_norm = np.clip((clutter - 26.0) / 75.0, 0.0, 1.0)

        # 3. White/bright lane-edge barrier cues (important for narrow paved roads)
        lane_line = (
            (hsv[:, :, 2] > 185)
            & (hsv[:, :, 1] < 48)
            & (np.abs(gx) > 35.0)
        ).astype(np.float32)
        lane_line = cv2.dilate(lane_line, np.ones((3, 3), np.uint8))

        # 4. Object exclusion mask so vehicle paint doesn't corrupt road surface color seed
        obj_mask = np.zeros((sh, sw), dtype=np.uint8)
        sx_scale = sw / float(w)
        sy_scale = sh / float(h)
        if detections:
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                px1 = max(0, int(x1 * sx_scale))
                py1 = max(0, int(y1 * sy_scale))
                px2 = min(sw, int(np.ceil(x2 * sx_scale)))
                py2 = min(sh, int(np.ceil(y2 * sy_scale)))
                obj_mask[py1:py2, px1:px2] = 255

        # 5. Adaptive road surface seed in lower-center corridor
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        seed_region = np.zeros((sh, sw), dtype=bool)
        seed_region[int(0.60 * sh) : int(0.92 * sh), int(0.32 * sw) : int(0.68 * sw)] = True
        seed_region &= (~veg_mask) & (obj_mask == 0) & (clutter_norm < 0.55)
        if self._cached_road_prior is not None and np.sum((self._cached_road_prior > 0.30) & seed_region) > 40:
            seed_region &= self._cached_road_prior > 0.25

        if np.sum(seed_region) < 30:
            seed_region = np.zeros((sh, sw), dtype=bool)
            seed_region[int(0.68 * sh) : int(0.92 * sh), int(0.36 * sw) : int(0.64 * sw)] = True
            seed_region &= ~veg_mask

        if np.sum(seed_region) >= 15:
            seed_pixels = lab[seed_region]
        else:
            seed_pixels = lab[int(0.75 * sh) : int(0.92 * sh), int(0.40 * sw) : int(0.60 * sw)].reshape(-1, 3)

        med_lab = np.median(seed_pixels, axis=0)
        # Weight chromaticity (a, b) stronger than luminance (L) to tolerate road shadows/puddles
        d_l = (lab[:, :, 0] - med_lab[0]) * 0.22
        d_a = (lab[:, :, 1] - med_lab[1]) * 1.15
        d_b = (lab[:, :, 2] - med_lab[2]) * 1.15
        dist = np.sqrt(d_l * d_l + d_a * d_a + d_b * d_b)
        color_sim = np.exp(-(dist / 30.0) ** 2)

        # 6. Combine cues into road likelihood map
        road_score = color_sim * (1.0 - 0.88 * veg_f) * (1.0 - 0.32 * clutter_norm)
        if self._cached_road_prior is not None and self._cached_nonroad_prior is not None:
            road_score = np.clip(
                0.78 * road_score
                + 0.42 * self._cached_road_prior
                - 0.55 * self._cached_nonroad_prior,
                0.0,
                1.0,
            )

        # Boost score slightly inside vehicle footprints that sit in the central corridor
        # (cars drive on the road, preventing a central car's shadow/paint from splitting the road!)
        if detections:
            for det in detections:
                if det.category == "vehicle":
                    x1, y1, x2, y2 = det.bbox
                    cx_d = 0.5 * (x1 + x2) / float(w)
                    if 0.22 <= cx_d <= 0.78 and y2 > 0.25 * h:
                        px1 = max(0, int(x1 * sx_scale))
                        py1 = max(0, int(y1 * sy_scale))
                        px2 = min(sw, int(np.ceil(x2 * sx_scale)))
                        py2 = min(sh, int(np.ceil(y2 * sy_scale)))
                        road_score[py1:py2, px1:px2] = np.maximum(
                            road_score[py1:py2, px1:px2], 0.52
                        )

        road_score = cv2.GaussianBlur(road_score.astype(np.float32), (5, 5), 0)

        # 7. Determine active vertical road extent y_top..y_bot
        row_max_score = np.max(road_score[:, int(0.20 * sw) : int(0.80 * sw)], axis=1)
        y_bot_s = int(0.92 * sh)
        y_top_s = int(0.18 * sh)
        for ys in range(int(0.12 * sh), int(0.45 * sh)):
            if np.mean(row_max_score[ys : ys + 4]) > 0.42:
                y_top_s = ys
                break
        y_top_s = int(np.clip(y_top_s, int(0.12 * sh), int(0.36 * sh)))

        # 8. Scanline-by-scanline road corridor boundary tracing (bottom-to-top)
        num_strips = 22
        ys_grid = np.linspace(y_top_s, y_bot_s, num_strips).astype(int)

        # Anchor bottom centerline
        bot_band = road_score[int(0.75 * sh) : y_bot_s + 1, int(0.25 * sw) : int(0.75 * sw)]
        col_weights = np.mean(bot_band, axis=0)
        xs_band = np.arange(int(0.25 * sw), int(0.75 * sw))
        if np.sum(col_weights > 0.35) > 5:
            cx_cur = float(np.average(xs_band, weights=np.maximum(col_weights - 0.25, 0.01)))
        else:
            cx_cur = 0.5 * sw

        xl_raw = np.zeros(num_strips, dtype=np.float32)
        xr_raw = np.zeros(num_strips, dtype=np.float32)
        strip_conf = np.zeros(num_strips, dtype=np.float32)
        prev_w: Optional[float] = None
        prev_cx: float = cx_cur

        for idx in range(num_strips - 1, -1, -1):
            yc = ys_grid[idx]
            y0 = max(0, yc - 2)
            y1_s = min(sh, yc + 3)
            prof = np.mean(road_score[y0:y1_s, :], axis=0)
            line_prof = np.max(lane_line[y0:y1_s, :], axis=0)

            # Re-center gently toward local high-road-score peak near previous cx_cur
            win_l = max(int(0.18 * sw), int(cx_cur - 0.10 * sw))
            win_r = min(int(0.82 * sw), int(cx_cur + 0.10 * sw))
            if win_r > win_l + 4:
                local_w = np.maximum(prof[win_l:win_r] - 0.25, 0.0)
                if np.sum(local_w) > 0.2:
                    target_cx = float(
                        np.average(np.arange(win_l, win_r), weights=local_w)
                    )
                    cx_step = float(np.clip(target_cx - prev_cx, -0.025 * sw, 0.025 * sw))
                    cx_cur = prev_cx + 0.5 * cx_step

            cx_i = int(np.clip(round(cx_cur), int(0.18 * sw), int(0.82 * sw)))

            # Scan LEFT from cx_i
            xl = max(4, cx_i - int(0.08 * sw))
            bad_run = 0
            for x in range(cx_i, 3, -1):
                if x < cx_i - int(0.06 * sw) and line_prof[x] > 0.5:
                    ext_mean = float(np.mean(prof[max(0, x - 6) : x]))
                    if ext_mean < 0.50:
                        xl = x
                        break
                if prof[x] < 0.31:
                    bad_run += 1
                    if bad_run >= 3:
                        xl = x + 2
                        break
                else:
                    bad_run = 0
                xl = x

            # Scan RIGHT from cx_i
            xr = min(sw - 4, cx_i + int(0.08 * sw))
            bad_run = 0
            for x in range(cx_i, sw - 3):
                if x > cx_i + int(0.06 * sw) and line_prof[x] > 0.5:
                    ext_mean = float(np.mean(prof[x + 1 : min(sw, x + 7)]))
                    if ext_mean < 0.50:
                        xr = x
                        break
                if prof[x] < 0.31:
                    bad_run += 1
                    if bad_run >= 3:
                        xr = x - 2
                        break
                else:
                    bad_run = 0
                xr = x

            # Prevent sudden width jumps upward (e.g., T-junction side branches)
            cur_w = float(xr - xl)
            if prev_w is not None and cur_w > prev_w * 1.04 + 2.0:
                capped_w = prev_w * 1.04 + 2.0
                mid_x = 0.5 * (xl + xr)
                if abs(xr - prev_cx) > abs(prev_cx - xl):
                    xr = xl + capped_w
                else:
                    xl = xr - capped_w
                if xr - xl > capped_w:
                    xl = mid_x - 0.5 * capped_w
                    xr = mid_x + 0.5 * capped_w

            # Enforce minimum plausible road width per depth
            min_w_s = (0.16 + 0.05 * (yc / float(sh))) * sw
            if xr - xl < min_w_s:
                half = 0.5 * min_w_s
                xl = max(4.0, cx_cur - half)
                xr = min(sw - 4.0, cx_cur + half)

            xl_raw[idx] = xl
            xr_raw[idx] = xr
            prev_w = float(xr - xl)
            prev_cx = 0.5 * (xl + xr)
            cx_cur = prev_cx
            strip_conf[idx] = float(np.mean(prof[int(xl) : int(xr) + 1])) if xr > xl else 0.0

        # 9. Spatial median filter + regularized perspective curve fit across y
        xl_med = cv2.medianBlur(xl_raw.reshape(-1, 1), 5).flatten()
        xr_med = cv2.medianBlur(xr_raw.reshape(-1, 1), 5).flatten()

        t_norm = (ys_grid - y_top_s) / max(1.0, float(y_bot_s - y_top_s))
        weights = np.clip(strip_conf, 0.15, 1.0)
        poly_l_1 = np.poly1d(np.polyfit(t_norm, xl_med, deg=1, w=weights))
        poly_r_1 = np.poly1d(np.polyfit(t_norm, xr_med, deg=1, w=weights))
        poly_l_2 = np.poly1d(np.polyfit(t_norm, xl_med, deg=2, w=weights))
        poly_r_2 = np.poly1d(np.polyfit(t_norm, xr_med, deg=2, w=weights))

        xl_fit_s = np.clip(0.72 * poly_l_1(t_norm) + 0.28 * poly_l_2(t_norm), 2.0, sw - 20.0)
        xr_fit_s = np.clip(0.72 * poly_r_1(t_norm) + 0.28 * poly_r_2(t_norm), 20.0, sw - 2.0)

        # Guarantee minimum road width and proper ordering
        for i in range(num_strips):
            min_w_s = (0.16 + 0.05 * (ys_grid[i] / float(sh))) * sw
            if xr_fit_s[i] - xl_fit_s[i] < min_w_s:
                mid = 0.5 * (xl_fit_s[i] + xr_fit_s[i])
                xl_fit_s[i] = max(2.0, mid - 0.5 * min_w_s)
                xr_fit_s[i] = min(sw - 2.0, mid + 0.5 * min_w_s)

        # Scale back to full frame coordinates
        y_top_full = int(round(y_top_s / sy_scale))
        y_bot_full = int(round(y_bot_s / sy_scale))
        if self._ema_y_top is None:
            self._ema_y_top = float(y_top_full)
        else:
            self._ema_y_top = 0.80 * self._ema_y_top + 0.20 * float(y_top_full)
        y_top_smooth = int(round(self._ema_y_top))

        y_vals = np.linspace(y_top_smooth, y_bot_full, num_strips)
        xl_full = xl_fit_s / sx_scale
        xr_full = xr_fit_s / sx_scale

        # 10. Temporal EMA stabilization (prevents flickering)
        if self._ema_xl is None or self._ema_xr is None:
            self._ema_xl = xl_full.copy()
            self._ema_xr = xr_full.copy()
        else:
            alpha = 0.24
            self._ema_xl = (1.0 - alpha) * self._ema_xl + alpha * xl_full
            self._ema_xr = (1.0 - alpha) * self._ema_xr + alpha * xr_full

        xl_out = np.clip(self._ema_xl, 4.0, w - 40.0)
        xr_out = np.clip(self._ema_xr, xl_out + 0.16 * w, w - 4.0)

        road_w = xr_out - xl_out
        x_div1 = xl_out + road_w / 3.0
        x_div2 = xl_out + (2.0 * road_w) / 3.0

        # Build polygons & road mask
        def _make_poly(left_arr: np.ndarray, right_arr: np.ndarray) -> np.ndarray:
            pts_l = np.stack([left_arr, y_vals], axis=1)
            pts_r = np.stack([right_arr[::-1], y_vals[::-1]], axis=1)
            return np.round(np.vstack([pts_l, pts_r])).astype(np.int32)

        polygons = {
            ZONE_NAMES[0]: _make_poly(xl_out, x_div1),
            ZONE_NAMES[1]: _make_poly(x_div1, x_div2),
            ZONE_NAMES[2]: _make_poly(x_div2, xr_out),
        }

        road_mask = np.zeros((h, w), dtype=np.uint8)
        full_poly = _make_poly(xl_out, xr_out)
        cv2.fillPoly(road_mask, [full_poly], 255)

        overall_conf = float(np.clip(np.mean(strip_conf) * 1.15, 0.0, 1.0))

        return RoadZones(
            y_vals=y_vals,
            x_left=xl_out,
            x_div1=x_div1,
            x_div2=x_div2,
            x_right=xr_out,
            polygons=polygons,
            road_mask=road_mask,
            confidence=overall_conf,
            y_top=y_top_smooth,
            y_bot=y_bot_full,
        )
