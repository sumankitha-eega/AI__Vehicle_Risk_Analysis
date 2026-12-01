"""EGO AUTONOMOUS VEHICLE identification and persistent identity tracking.

The ego vehicle is the WHITE car in the MIDDLE of the road.  It is NOT chosen by
a detection-confidence value.  It is chosen from:

* initial position   -> must stand in the CENTER zone, close to its centre line
* visual appearance  -> fraction of white / light-silver body pixels
* size               -> the nearby (large) car beats a distant small one
* tracking continuity-> evidence is averaged over several frames of the same track

If the evidence is not clear (two similar candidates, no white car) NO ego is
assigned automatically and the shot is reported as "needs manual selection".
Manual selection is possible through ``input/ego_selection.json`` or the
interactive ``--select-ego`` mode (click on the ego car at the start of a shot).

Once locked, the identity ``EGO-1`` is kept even if the underlying tracker
changes its numeric ID: the ego is re-linked by position + appearance.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .road_segmenter import RoadZones
from .tracker import TrackedObject

EGO_LABEL = "EGO AUTONOMOUS VEHICLE"
EGO_UID = "EGO-1"

ACQ_MIN_HITS = 3        # frames of evidence needed for an automatic decision
ACQ_MAX_FRAMES = 90     # keep trying this long after a shot starts
MIN_SCORE = 0.15        # minimal mean evidence score
DOMINANCE = 1.35        # best must beat runner-up by this factor
COAST_FRAMES = 10       # draw predicted ego box this long when detection drops
LOST_FRAMES = 150       # re-link attempts continue this long


def white_fraction(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    """Fraction of body pixels that look white / light silver (low S, high V)."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if w < 6 or h < 6:
        return 0.0
    cx1, cx2 = x1 + int(0.2 * w), x2 - int(0.2 * w)
    cy1, cy2 = y1 + int(0.2 * h), y2 - int(0.15 * h)
    crop = frame[max(0, cy1):cy2, max(0, cx1):cx2]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 125)
    return float(white.mean())


def _hist(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    x1, y1, x2, y2 = bbox
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.shape[0] < 6 or crop.shape[1] < 6:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
    cv2.normalize(h, h, 1.0, 0.0, cv2.NORM_L1)
    return h


def iou(a: Sequence[int], b: Sequence[int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / float(max(1, ua))


def candidate_score(
    frame: np.ndarray, trk: TrackedObject, zones: RoadZones, frame_w: int, frame_h: int
) -> float:
    """Ego-likelihood evidence (0..~1.2) for one tracked car.  Confidence is NOT used."""
    if trk.category != "vehicle" or trk.class_name != "Car":
        return 0.0
    if zones.assign_zone(trk.bbox) != "CENTER":
        return 0.0
    x1, y1, x2, y2 = trk.bbox
    by = 0.88 * y2 + 0.12 * y1
    b = zones.boundaries_at_y(by)
    if b is None:
        return 0.0
    _, d1, d2, _ = b
    cx = 0.5 * (x1 + x2)
    half = max(1.0, 0.5 * (d2 - d1))
    centrality = float(np.clip(1.0 - abs(cx - 0.5 * (d1 + d2)) / half, 0.0, 1.0))
    ratio = ((x2 - x1) * (y2 - y1)) / float(frame_w * frame_h)
    size_f = float(np.clip(np.sqrt(ratio) / 0.25, 0.3, 1.2))
    return white_fraction(frame, trk.bbox) * (0.4 + 0.6 * centrality) * size_f


def load_manual_selection(path: Path) -> Dict[int, dict]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {int(k): v for k, v in raw.items() if not str(k).startswith("_")}
    except (ValueError, OSError):
        print(f"[WARN] Could not parse {path}; ignoring manual ego selection.")
        return {}


def interactive_select(
    video_path: Path, shots: List[Tuple[int, int]], out_json: Path, existing: Dict[int, dict],
    only: Optional[Sequence[int]] = None,
) -> Dict[int, dict]:
    """Click on the ego car at the start of every shot (ESC = no ego in this shot)."""
    cap = cv2.VideoCapture(str(video_path))
    chosen: Dict[int, dict] = dict(existing)
    for i, (s, e) in enumerate(shots):
        if only is not None and i not in only:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, s + min(5, (e - s) // 2))
        ok, frame = cap.read()
        if not ok:
            continue
        pt: List[Tuple[int, int]] = []

        def cb(event, x, y, flags, param):  # noqa: ANN001
            if event == cv2.EVENT_LBUTTONDOWN:
                pt[:] = [(x, y)]

        win = "Click the EGO car (white car in the middle). ENTER=confirm  ESC=none in this shot"
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, cb)
        while True:
            view = frame.copy()
            cv2.putText(view, f"Shot {i} (frames {s}-{e - 1})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if pt:
                cv2.circle(view, pt[0], 8, (255, 0, 255), 2)
            cv2.imshow(win, view)
            k = cv2.waitKey(30) & 0xFF
            if k == 27:
                chosen[i] = {"none": True}
                break
            if k in (13, 10) and pt:
                chosen[i] = {"point": [int(pt[0][0]), int(pt[0][1])]}
                break
        cv2.destroyWindow(win)
    cap.release()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({str(k): v for k, v in chosen.items()}, indent=2), encoding="utf-8")
    print(f"[INFO] Manual ego selection saved to {out_json}")
    return chosen


class EgoManager:
    """Selects the ego vehicle per shot and keeps its identity alive across frames."""

    def __init__(self, manual: Optional[Dict[int, dict]] = None) -> None:
        self.manual = manual or {}
        self.shot_index = -1
        self.shot_start = 0
        self.track_id: Optional[int] = None
        self.state = "SEARCHING"  # SEARCHING | LOCKED | LOST | UNCERTAIN | NONE
        self.how = ""             # "auto" | "manual"
        self._evidence: Dict[int, List[float]] = {}
        self._last: Optional[TrackedObject] = None
        self._last_hist: Optional[np.ndarray] = None
        self._frames_missing = 0
        self.shot_report: Dict[int, dict] = {}
        self.relinks = 0

    # ------------------------------------------------------------------ shots
    def start_shot(self, shot_index: int, shot_start: int) -> None:
        self.shot_index = shot_index
        self.shot_start = shot_start
        self.track_id = None
        self.state = "SEARCHING"
        self.how = ""
        self._evidence = {}
        self._last = None
        self._last_hist = None
        self._frames_missing = 0
        self.shot_report[shot_index] = {"status": "SEARCHING", "how": "", "frames_with_ego": 0}
        if self.manual.get(shot_index, {}).get("none"):
            self.state = "NONE"
            self.shot_report[shot_index]["status"] = "NONE (manual: no ego in this shot)"

    @property
    def status_text(self) -> str:
        return {
            "LOCKED": "TRACKING",
            "SEARCHING": "SEARCHING",
            "LOST": "LOST (re-linking)",
            "UNCERTAIN": "NOT IDENTIFIED",
            "NONE": "NOT IN THIS SHOT",
        }.get(self.state, self.state)

    # ----------------------------------------------------------------- update
    def update(
        self,
        frame_idx: int,
        frame: np.ndarray,
        tracks: List[TrackedObject],
        zones: RoadZones,
    ) -> Optional[TrackedObject]:
        """Mark the ego among ``tracks`` (sets ``is_ego``) and return it (or a predicted copy)."""
        h, w = frame.shape[:2]
        rel = frame_idx - self.shot_start

        if self.state == "NONE":
            return None

        if self.state in ("SEARCHING", "UNCERTAIN") and self.track_id is None:
            self._try_acquire(rel, frame, tracks, zones, w, h)

        ego: Optional[TrackedObject] = None
        if self.track_id is not None:
            ego = next((t for t in tracks if t.track_id == self.track_id), None)
            if ego is None:
                ego = self._relink(frame, tracks)
                if ego is not None:
                    self.relinks += 1
            if ego is not None:
                self._frames_missing = 0
                self.state = "LOCKED"
                self._remember(frame, ego)
            else:
                self._frames_missing += 1
                if self._frames_missing > LOST_FRAMES:
                    self.state = "LOST"
                    self.track_id = None  # fall back to acquisition again
                elif self._frames_missing <= COAST_FRAMES and self._last is not None:
                    ego = self._predicted_copy(w, h)
                else:
                    self.state = "LOST"

        if ego is not None:
            ego.is_ego = True
            ego.ego_uid = EGO_UID
            self.shot_report[self.shot_index]["frames_with_ego"] += 1
            self.shot_report[self.shot_index]["status"] = "TRACKED"
            self.shot_report[self.shot_index]["how"] = self.how
        elif self.state == "SEARCHING" and rel > ACQ_MAX_FRAMES:
            self.state = "UNCERTAIN"
            self.shot_report[self.shot_index]["status"] = "NOT IDENTIFIED - manual selection needed"
        return ego

    # -------------------------------------------------------------- internals
    def _try_acquire(
        self, rel: int, frame: np.ndarray, tracks: List[TrackedObject], zones: RoadZones, w: int, h: int
    ) -> None:
        cars = [t for t in tracks if t.category == "vehicle"]
        man = self.manual.get(self.shot_index)
        if man:
            chosen: Optional[TrackedObject] = None
            if "point" in man:
                px, py = man["point"]
                inside = [t for t in cars if t.bbox[0] <= px <= t.bbox[2] and t.bbox[1] <= py <= t.bbox[3]]
                if inside:
                    chosen = min(inside, key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]))
            elif "bbox" in man:
                best = max(cars, key=lambda t: iou(t.bbox, man["bbox"]), default=None)
                if best is not None and iou(best.bbox, man["bbox"]) > 0.3:
                    chosen = best
            if chosen is not None:
                self._lock(chosen, frame, "manual")
            return

        for t in cars:
            sc = candidate_score(frame, t, zones, w, h)
            self._evidence.setdefault(t.track_id, []).append(sc)
        means = {tid: float(np.mean(v)) for tid, v in self._evidence.items()}
        if not means:
            return
        ranked = sorted(means.items(), key=lambda kv: kv[1], reverse=True)
        best_id, best_sc = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        hits = len(self._evidence[best_id])
        # Strong, unambiguous evidence locks immediately; weaker evidence needs a few frames
        strong = best_sc >= 2 * MIN_SCORE
        if (strong or hits >= ACQ_MIN_HITS) and best_sc >= MIN_SCORE and best_sc >= DOMINANCE * second:
            chosen = next((t for t in cars if t.track_id == best_id), None)
            if chosen is not None:
                self._lock(chosen, frame, "auto")

    def _lock(self, trk: TrackedObject, frame: np.ndarray, how: str) -> None:
        self.track_id = trk.track_id
        self.how = how
        self.state = "LOCKED"
        self._remember(frame, trk)

    def _remember(self, frame: np.ndarray, trk: TrackedObject) -> None:
        self.track_id = trk.track_id
        self._last = dataclasses.replace(trk)
        hist = _hist(frame, trk.bbox)
        if hist is not None:
            self._last_hist = hist if self._last_hist is None else 0.85 * self._last_hist + 0.15 * hist

    def _relink(self, frame: np.ndarray, tracks: List[TrackedObject]) -> Optional[TrackedObject]:
        if self._last is None:
            return None
        lx1, ly1, lx2, ly2 = self._last.bbox
        lcx, lcy = 0.5 * (lx1 + lx2), 0.5 * (ly1 + ly2)
        size = max(lx2 - lx1, ly2 - ly1)
        reach = 0.9 * size + 6.0 * min(self._frames_missing, 20)
        best: Optional[TrackedObject] = None
        best_score = 0.0
        for t in tracks:
            if t.category != "vehicle":
                continue
            cx, cy = 0.5 * (t.bbox[0] + t.bbox[2]), 0.5 * (t.bbox[1] + t.bbox[3])
            dist = float(np.hypot(cx - lcx, cy - lcy))
            if dist > reach:
                continue
            overlap = iou(t.bbox, self._last.bbox)
            corr = 0.0
            hist = _hist(frame, t.bbox)
            if hist is not None and self._last_hist is not None:
                corr = float(cv2.compareHist(self._last_hist, hist, cv2.HISTCMP_CORREL))
            if overlap < 0.3 and corr < 0.45:
                continue
            score = overlap + max(0.0, corr) + (1.0 - dist / max(1.0, reach))
            if score > best_score:
                best, best_score = t, score
        return best

    def _predicted_copy(self, w: int, h: int) -> TrackedObject:
        assert self._last is not None
        vx, vy = self._last.velocity_px_s
        k = self._frames_missing / 30.0
        dx, dy = int(round(vx * k)), int(round(vy * k))
        x1, y1, x2, y2 = self._last.bbox
        box = (
            int(np.clip(x1 + dx, 0, w - 2)),
            int(np.clip(y1 + dy, 0, h - 2)),
            int(np.clip(x2 + dx, 1, w - 1)),
            int(np.clip(y2 + dy, 1, h - 1)),
        )
        return dataclasses.replace(self._last, bbox=box, predicted=True)
