"""Stable LEFT / CENTER / RIGHT road-zone geometry.

Design (replaces the per-frame road estimation that made zones jitter):

1. The video is split into shots (hard cuts).
2. For every shot the road trapezoid is estimated ONCE, before the main pass,
   from a handful of frames sampled across the shot (median fusion, straight
   left/right road edges).  No vehicle detections, track IDs or risk scores are
   used, so nothing that changes frame-to-frame can move the zones.
3. The three zones are the left/centre/right thirds of that trapezoid, so every
   boundary is a straight line converging toward the road's vanishing point.
4. During the main pass the geometry is reused unchanged ("static" mode).  In
   the optional "stabilized" mode only ONE rigid, heavily smoothed
   scale+translation (estimated from background feature tracking) is applied
   to the whole frozen trapezoid, so the zone shape never deforms.

A manual per-shot override (``input/zone_overrides.json``) is supported for
shots where automatic road estimation is not trustworthy (e.g. curved roads).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import ZONE_NAMES
from .road_segmenter import RoadSegmenter, RoadZones

Box = Tuple[int, int, int, int]
_N_ROWS = 12  # sample rows used to describe the (straight) edges


@dataclass
class ShotGeometry:
    """Frozen reference geometry of one shot (reference-frame pixel coords)."""

    shot_index: int
    start_frame: int
    end_frame: int  # exclusive
    # Trapezoid corners: top-left, top-right, bottom-right, bottom-left
    corners: np.ndarray
    source: str  # "auto" | "override" | "default"
    n_samples: int = 0
    spread_px: float = 0.0  # disagreement between sampled frames (diagnostic)
    mode: str = "static"  # "static" | "stabilized"


def detect_shots(video_path: Path, threshold: float) -> List[Tuple[int, int]]:
    """Return [(start, end_exclusive)] for every shot using HSV-histogram cuts."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    prev = None
    starts = [0]
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) >= threshold:
            starts.append(idx)
        prev = hist
        idx += 1
    cap.release()
    total = idx
    ends = starts[1:] + [total]
    return list(zip(starts, ends))


def _default_corners(w: int, h: int) -> np.ndarray:
    yb, yt = 0.92 * h, 0.30 * h
    return np.array(
        [[0.40 * w, yt], [0.60 * w, yt], [0.88 * w * 0.9, yb], [0.12 * w, yb]],
        dtype=np.float64,
    )


def _fit_edge(y: np.ndarray, x: np.ndarray) -> Tuple[float, float]:
    """Least-squares straight line x = a + b*y."""
    b, a = np.polyfit(y, x, 1)
    return float(a), float(b)


def build_shot_geometry(
    video_path: Path,
    shot_index: int,
    start: int,
    end: int,
    frame_w: int,
    frame_h: int,
    use_semantic_prior: bool,
    override: Optional[dict] = None,
    n_samples: int = 9,
) -> ShotGeometry:
    """Estimate frozen road trapezoid for one shot (no detections involved)."""
    mode = "static"
    if override and override.get("mode") in ("static", "stabilized"):
        mode = override["mode"]

    if override and "polygon" in override:
        pts = np.array(override["polygon"], dtype=np.float64)
        if pts.shape == (4, 2):
            return ShotGeometry(shot_index, start, end, pts, "override", 0, 0.0, mode)

    length = max(1, end - start)
    margin = min(4, length // 4)
    sample_idx = np.unique(
        np.linspace(start + margin, end - 1 - margin, num=min(n_samples, length)).astype(int)
    )

    segmenter = RoadSegmenter(use_semantic_prior=use_semantic_prior)
    cap = cv2.VideoCapture(str(video_path))
    tops: List[float] = []
    rows: List[np.ndarray] = []  # each: [xl_top, xl_bot, xr_top, xr_bot]
    y_tops: List[float] = []
    y_bots: List[float] = []
    for fi in sample_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if not ok:
            continue
        segmenter.reset()  # every sample independent: no temporal state at all
        rz = segmenter.segment(frame, detections=None, force_prior_refresh=True)
        yt, yb = float(rz.y_vals[0]), float(rz.y_vals[-1])
        # Fit straight edges on the lower 80 % of the strip (top rows are least reliable)
        sel = rz.y_vals >= yt + 0.2 * (yb - yt)
        al, bl = _fit_edge(rz.y_vals[sel], rz.x_left[sel])
        ar, br = _fit_edge(rz.y_vals[sel], rz.x_right[sel])
        rows.append(np.array([al + bl * yt, al + bl * yb, ar + br * yt, ar + br * yb]))
        y_tops.append(yt)
        y_bots.append(yb)
    cap.release()

    if len(rows) < 2:
        return ShotGeometry(shot_index, start, end, _default_corners(frame_w, frame_h), "default", len(rows), 0.0, mode)

    arr = np.stack(rows)
    med = np.median(arr, axis=0)
    spread = float(np.median(np.abs(arr - med)))
    yt = float(np.median(y_tops))
    yb = float(np.median(y_bots))
    xl_t, xl_b, xr_t, xr_b = [float(v) for v in med]

    # Sanity checks -> fall back to a neutral perspective trapezoid
    bottom_w = xr_b - xl_b
    top_w = xr_t - xl_t
    ok_geom = (
        bottom_w > 0.28 * frame_w
        and top_w > 0.04 * frame_w
        and top_w < bottom_w * 1.02
        and yb - yt > 0.22 * frame_h
    )
    corners = np.array([[xl_t, yt], [xr_t, yt], [xr_b, yb], [xl_b, yb]], dtype=np.float64)
    source = "auto"
    if not ok_geom:
        corners = _default_corners(frame_w, frame_h)
        source = "default"
    return ShotGeometry(shot_index, start, end, corners, source, len(rows), spread, mode)


def load_overrides(path: Path) -> Dict[int, dict]:
    """Load optional ``{"<shot_index>": {"polygon": [[x,y]x4], "mode": "static"}}``."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {int(k): v for k, v in raw.items() if not str(k).startswith("_")}
    except (ValueError, OSError):
        print(f"[WARN] Could not parse {path}; ignoring zone overrides.")
        return {}


def corners_to_roadzones(
    corners: np.ndarray, frame_w: int, frame_h: int, confidence: float = 1.0
) -> RoadZones:
    """Convert a trapezoid (TL, TR, BR, BL) into the RoadZones structure used downstream.

    Left and right edges are straight lines; the dividers are the 1/3 and 2/3
    points between them at every height, so they are straight too.
    """
    tl, tr, br, bl = corners
    y_top, y_bot = float(tl[1]), float(bl[1])
    y_vals = np.linspace(y_top, y_bot, _N_ROWS)
    t = (y_vals - y_top) / max(1e-6, y_bot - y_top)
    x_left = tl[0] + (bl[0] - tl[0]) * t
    x_right = tr[0] + (br[0] - tr[0]) * t
    width = x_right - x_left
    x_div1 = x_left + width / 3.0
    x_div2 = x_left + 2.0 * width / 3.0

    def poly(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        pts = np.vstack([np.stack([a, y_vals], 1), np.stack([b[::-1], y_vals[::-1]], 1)])
        return np.round(pts).astype(np.int32)

    polygons = {
        ZONE_NAMES[0]: poly(x_left, x_div1),
        ZONE_NAMES[1]: poly(x_div1, x_div2),
        ZONE_NAMES[2]: poly(x_div2, x_right),
    }
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly(x_left, x_right)], 255)
    return RoadZones(
        y_vals=y_vals,
        x_left=x_left,
        x_div1=x_div1,
        x_div2=x_div2,
        x_right=x_right,
        polygons=polygons,
        road_mask=mask,
        confidence=confidence,
        y_top=int(round(y_top)),
        y_bot=int(round(y_bot)),
    )


class _RigidStabilizer:
    """Translation-only tracker of far-field background (no shape change), smoothed + clamped."""

    def __init__(self, frame_w: int, frame_h: int, alpha: float = 0.18) -> None:
        self.w, self.h = frame_w, frame_h
        self.alpha = alpha
        self.prev_gray: Optional[np.ndarray] = None
        self.s, self.tx, self.ty = 1.0, 0.0, 0.0  # raw cumulative (about frame centre)
        self.ss, self.stx, self.sty = 1.0, 0.0, 0.0  # smoothed
        self.last_inliers = 0

    def update(self, frame: np.ndarray, boxes: Sequence[Box]) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            self.prev_gray = gray
            return
        mask = np.zeros(gray.shape, np.uint8)
        # Far-field band only: near-field road texture expands with forward motion and
        # would be mistaken for camera zoom/shift.
        mask[int(0.08 * self.h): int(0.42 * self.h), :] = 255
        for x1, y1, x2, y2 in boxes:  # moving objects must not drive camera estimate
            pad = 8
            mask[max(0, y1 - pad): y2 + pad, max(0, x1 - pad): x2 + pad] = 0
        p0 = cv2.goodFeaturesToTrack(self.prev_gray, 250, 0.01, 8, mask=mask)
        if p0 is not None and len(p0) >= 20:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
            good = st.ravel() == 1
            if good.sum() >= 20:
                a, b = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)
                flow = b - a
                med = np.median(flow, axis=0)
                inl = np.linalg.norm(flow - med, axis=1) < 2.0
                if int(inl.sum()) >= 15 and inl.mean() >= 0.5:
                    d = np.median(flow[inl], axis=0)
                    self.tx += float(d[0])
                    self.ty += float(d[1])
                    self.last_inliers = int(inl.sum())
        self.prev_gray = gray
        k = self.alpha
        self.tx = float(np.clip(self.tx, -0.25 * self.w, 0.25 * self.w))
        self.ty = float(np.clip(self.ty, -0.10 * self.h, 0.10 * self.h))
        self.stx += k * (self.tx - self.stx)
        self.sty += k * (self.ty - self.sty)

    def apply(self, corners: np.ndarray) -> np.ndarray:
        c = np.array([self.w / 2.0, self.h / 2.0])
        return (corners - c) * self.ss + c + np.array([self.stx, self.sty])


class ZoneManager:
    """Provides the frozen RoadZones for each frame of the video."""

    def __init__(
        self,
        geometries: List[ShotGeometry],
        frame_w: int,
        frame_h: int,
        force_mode: Optional[str] = None,
    ) -> None:
        self.geoms = geometries
        self.w, self.h = frame_w, frame_h
        self.force_mode = force_mode
        self._static_cache: Dict[int, RoadZones] = {}
        self._stab: Optional[_RigidStabilizer] = None
        self._cur_shot = -1

    def shot_of(self, frame_idx: int) -> ShotGeometry:
        for g in self.geoms:
            if g.start_frame <= frame_idx < g.end_frame:
                return g
        return self.geoms[-1]

    def zones_for_frame(
        self, frame_idx: int, frame: np.ndarray, object_boxes: Sequence[Box] = ()
    ) -> RoadZones:
        g = self.shot_of(frame_idx)
        mode = self.force_mode or g.mode
        if g.shot_index not in self._static_cache:
            self._static_cache[g.shot_index] = corners_to_roadzones(g.corners, self.w, self.h)
        if mode != "stabilized":
            return self._static_cache[g.shot_index]  # identical object every frame
        if g.shot_index != self._cur_shot:
            self._stab = _RigidStabilizer(self.w, self.h)
            self._cur_shot = g.shot_index
        assert self._stab is not None
        self._stab.update(frame, object_boxes)
        return corners_to_roadzones(self._stab.apply(g.corners), self.w, self.h)
