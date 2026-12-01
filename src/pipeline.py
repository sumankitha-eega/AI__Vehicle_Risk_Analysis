"""End-to-end frame-by-frame autonomous vehicle risk analysis pipeline."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from .config import DEFAULT_CONF_THRESHOLD, DEFAULT_YOLO_MODEL, SCENE_CUT_HIST_THRESHOLD, ZONE_NAMES
from .detector import ObjectDetector
from .risk_engine import RiskAnalysisEngine
from .ego import EgoManager, iou as ego_iou, interactive_select, load_manual_selection
from .zones import ZoneManager, build_shot_geometry, detect_shots, load_overrides
from .config import INPUT_DIR, OUTPUT_DIR
from .tracker import MultiObjectTracker
from .video_io import VideoExporter, VideoMetadata, iter_video_frames, probe_video_metadata
from .visualizer import VideoOverlayRenderer


class _SceneCutDetector:
    """Detects abrupt scene transitions via HSV histogram Bhattacharyya distance."""

    def __init__(self, threshold: float = SCENE_CUT_HIST_THRESHOLD) -> None:
        self.threshold = threshold
        self._prev_hist: Optional[np.ndarray] = None

    def is_scene_cut(self, frame_bgr: np.ndarray) -> bool:
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)

        if self._prev_hist is None:
            self._prev_hist = hist
            return False

        dist = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        self._prev_hist = hist
        return dist >= self.threshold


@dataclass
class AnalysisSummary:
    """Verified runtime summary produced after processing the full video."""

    input_video: str
    output_video: str
    resolution: str
    fps: float
    duration_sec: float
    frames_processed: int
    audio_preserved: bool
    encoder_notes: str
    processing_time_sec: float
    scene_cuts_detected: int
    mean_zone_risks: Dict[str, float]
    recommendation_counts: Dict[str, int]
    unique_tracks_seen: int
    mean_vehicles_per_frame: float
    mean_pedestrians_per_frame: float
    mean_obstacles_per_frame: float
    shots: list = None
    max_zone_boundary_shift_px_within_shot: float = 0.0
    ego_frames_tracked: int = 0


class VideoRiskPipeline:
    @staticmethod
    def _save_zone_previews(video_path, geoms, zone_mgr, out_dir) -> None:
        """One JPEG per shot showing the frozen zones, so they can be checked quickly."""
        from .config import ZONE_COLORS_BGR
        out_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video_path))
        for g in geoms:
            cap.set(cv2.CAP_PROP_POS_FRAMES, (g.start_frame + g.end_frame) // 2)
            ok, fr = cap.read()
            if not ok:
                continue
            rz = zone_mgr.zones_for_frame(g.start_frame, fr, [])
            ov = fr.copy()
            for z, poly in rz.polygons.items():
                cv2.fillPoly(ov, [poly], ZONE_COLORS_BGR[z])
            cv2.imwrite(str(out_dir / f"shot_{g.shot_index}.jpg"), cv2.addWeighted(ov, 0.3, fr, 0.7, 0))
        cap.release()

    """Orchestrates detection, tracking, road segmentation, risk analysis, and MP4 export."""

    def __init__(
        self,
        model_name: str = DEFAULT_YOLO_MODEL,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        use_semantic_prior: bool = True,
        detect_hazards: bool = True,
        zone_mode: str = "static",
        select_ego: bool = False,
    ) -> None:
        self.zone_mode = zone_mode
        self.select_ego = select_ego
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.use_semantic_prior = use_semantic_prior
        self.detect_hazards = detect_hazards


    # ------------------------------------------------------------------ shared
    def _setup(self, input_path: Path, meta, interactive: bool = False, only_shots=None):
        """Shots, frozen zone geometry (once per shot) and ego manager."""
        shots = detect_shots(input_path, SCENE_CUT_HIST_THRESHOLD)
        overrides = load_overrides(INPUT_DIR / "zone_overrides.json")
        geoms = [
            build_shot_geometry(input_path, i, st, en, meta.width, meta.height,
                                self.use_semantic_prior, overrides.get(i))
            for i, (st, en) in enumerate(shots)
        ]
        for g in geoms:
            print(f"[ZONES] shot {g.shot_index} frames {g.start_frame}-{g.end_frame - 1}: "
                  f"{g.source} (sample spread {g.spread_px:.1f}px) mode={self.zone_mode if self.zone_mode != 'static' else g.mode}")
        zone_mgr = ZoneManager(geoms, meta.width, meta.height,
                               force_mode=self.zone_mode if self.zone_mode != "static" else None)
        self._save_zone_previews(input_path, geoms, zone_mgr, OUTPUT_DIR / "zone_preview")
        manual_path = INPUT_DIR / "ego_selection.json"
        manual = load_manual_selection(manual_path)
        if interactive:
            sel = [(i, sh) for i, sh in enumerate(shots) if only_shots is None or i in only_shots]
            manual = interactive_select(input_path, shots, manual_path, manual, only=only_shots)
        return shots, geoms, zone_mgr, EgoManager(manual)

    def _manual_fix(self, input_path: Path, failed_shots) -> None:
        shots = detect_shots(input_path, SCENE_CUT_HIST_THRESHOLD)
        interactive_select(input_path, shots, INPUT_DIR / "ego_selection.json",
                           load_manual_selection(INPUT_DIR / "ego_selection.json"), only=list(failed_shots))

    def _detect(self, detector, frame, zone_mgr, idx):
        dets = detector.detect(frame)
        if self.detect_hazards:
            rz = zone_mgr.zones_for_frame(idx, frame, [d.bbox for d in dets])
            dets = dets + detector.detect_road_hazards(frame, rz.road_mask, dets)
        return dets

    @staticmethod
    def _step(idx, frame, all_dets, zone_mgr, tracker, ego_mgr, risk_engine, meta):
        """Per-frame logic shared by validation and final rendering (zones never see tracks/risk)."""
        road_zones = zone_mgr.zones_for_frame(idx, frame, [d.bbox for d in all_dets])
        tracks = tracker.update(all_dets, meta.width, meta.height)
        ego = ego_mgr.update(idx, frame, tracks, road_zones)
        if ego is not None:
            # a second box on the ego car must never appear as an ordinary "Car"
            tracks = [t for t in tracks if t.is_ego or ego_iou(t.bbox, ego.bbox) < 0.5]
        risk_tracks = tracks + ([ego] if ego is not None and ego.predicted else [])
        risk = risk_engine.evaluate(risk_tracks, road_zones, meta.width, meta.height,
                                    ego=ego, ego_status=ego_mgr.status_text)
        return road_zones, tracks, ego, risk, risk_tracks

    # ------------------------------------------------------------------- cache
    def _cache_path(self) -> Path:
        return OUTPUT_DIR / "detections_cache.pkl"

    def _cache_key(self, input_path: Path, meta) -> dict:
        st = input_path.stat()
        return {"size": st.st_size, "mtime": int(st.st_mtime), "frames": meta.frame_count,
                "model": self.model_name, "conf": self.conf_threshold, "hazards": self.detect_hazards}

    def _load_cache(self, input_path: Path, meta):
        import pickle
        p = self._cache_path()
        if not p.exists():
            return None
        try:
            blob = pickle.loads(p.read_bytes())
            if blob.get("key") == self._cache_key(input_path, meta):
                print(f"[INFO] Reusing cached detections ({p.name}).")
                return blob["dets"]
        except Exception:  # corrupt / old cache -> recompute
            pass
        return None

    # -------------------------------------------------------------- validation
    def validate(self, input_path: Path, preview_dir: Path, max_frames: Optional[int] = None, interactive_fix: bool = False) -> dict:
        """Detect + track + ego-check the whole video WITHOUT encoding it.

        Saves begin / middle / end preview frames of every shot, and decides per shot whether the
        same car stayed identified as EGO AUTONOMOUS VEHICLE.  Detections are cached so the
        final render does not run YOLO again.
        """
        import json
        import pickle
        meta = probe_video_metadata(input_path)
        shots, geoms, zone_mgr, ego_mgr = self._setup(input_path, meta)
        cache = self._load_cache(input_path, meta)
        detector = None if cache is not None else ObjectDetector(model_name=self.model_name, conf_threshold=self.conf_threshold)
        new_cache: dict = {}
        tracker = MultiObjectTracker(fps=meta.fps)
        risk_engine = RiskAnalysisEngine()
        renderer = VideoOverlayRenderer(meta.width, meta.height)
        shot_starts = {st: i for i, (st, _) in enumerate(shots)}
        pick = {}
        for i, (st, en) in enumerate(shots):
            pick[st + min(3, en - st - 1)] = (i, "begin")
            pick[(st + en) // 2] = (i, "middle")
            pick[en - 2 if en - st > 2 else st] = (i, "end")
        stats = {i: {"frames": 0, "with_ego": 0, "jumps": 0, "center": 0, "prev": None, "lost_after_lock": 0, "locked": False}
                 for i in range(len(shots))}
        preview_dir.mkdir(parents=True, exist_ok=True)
        for old in preview_dir.glob("shot_*_*.jpg"):
            old.unlink()
        for idx, frame in iter_video_frames(input_path):
            if max_frames is not None and idx >= max_frames:
                break
            if idx in shot_starts:
                tracker.reset(); risk_engine.reset(); ego_mgr.start_shot(shot_starts[idx], idx)
            if cache is not None:
                all_dets = cache[idx]
            else:
                all_dets = self._detect(detector, frame, zone_mgr, idx)
                new_cache[idx] = all_dets
            road_zones, tracks, ego, risk, risk_tracks = self._step(
                idx, frame, all_dets, zone_mgr, tracker, ego_mgr, risk_engine, meta)
            si = zone_mgr.shot_of(idx).shot_index
            st = stats[si]
            st["frames"] += 1
            if ego is not None:
                st["locked"] = True
                st["with_ego"] += 1
                st["center"] += int(ego.zone == "CENTER")
                cx, cy = 0.5 * (ego.bbox[0] + ego.bbox[2]), 0.5 * (ego.bbox[1] + ego.bbox[3])
                if st["prev"] is not None and np.hypot(cx - st["prev"][0], cy - st["prev"][1]) > 0.6 * (ego.bbox[2] - ego.bbox[0]) + 20:
                    st["jumps"] += 1
                st["prev"] = (cx, cy)
            elif st["locked"]:
                st["lost_after_lock"] += 1
            if idx in pick:
                shot_i, tag = pick[idx]
                img = renderer.render(frame, road_zones, risk_tracks, risk, idx, meta.fps)
                cv2.imwrite(str(preview_dir / f"shot_{shot_i}_{tag}.jpg"), img)
            if idx % 100 == 0:
                print(f"[VALIDATE] frame {idx}/{meta.frame_count}")
        if cache is None and max_frames is None:
            self._cache_path().parent.mkdir(parents=True, exist_ok=True)
            self._cache_path().write_bytes(pickle.dumps({"key": self._cache_key(input_path, meta), "dets": new_cache}))

        report = {"shots": [], "all_ok": True, "failed_shots": []}
        for i, (st_, en_) in enumerate(shots):
            s_ = stats[i]
            manual_none = ego_mgr.manual.get(i, {}).get("none")
            n = max(1, s_["frames"])
            present = s_["with_ego"] / n
            ok = bool(manual_none) or (s_["locked"] and present >= 0.90 and s_["jumps"] == 0 and s_["center"] / max(1, s_["with_ego"]) >= 0.5)
            reason = "" if ok else (
                "ego never identified" if not s_["locked"] else
                f"ego present in only {present:.0%} of frames" if present < 0.90 else
                f"{s_['jumps']} position jumps (possible identity switch)" if s_["jumps"] else
                "ego mostly outside CENTER zone")
            report["shots"].append({"shot": i, "frames": [st_, en_ - 1], "ego_present_fraction": round(present, 3),
                                    "position_jumps": s_["jumps"], "id_relinks_total": ego_mgr.relinks,
                                    "ok": ok, "reason": reason})
            if not ok:
                report["all_ok"] = False
                report["failed_shots"].append(i)
        (preview_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for r in report["shots"]:
            print(f"[VALIDATE] shot {r['shot']}: {'OK' if r['ok'] else 'FAILED - ' + r['reason']} (ego present {r['ego_present_fraction']:.0%})")
        return report

    def run(
        self,
        input_path: Path,
        output_path: Path,
        max_frames: Optional[int] = None,
        progress_interval: int = 100,
    ) -> AnalysisSummary:
        t_start = time.time()
        meta: VideoMetadata = probe_video_metadata(input_path)
        print(
            f"[INFO] Input: {meta.path.name} | {meta.width}x{meta.height} | "
            f"{meta.fps:.2f} FPS | {meta.frame_count} frames | "
            f"{meta.duration_sec:.2f}s | Audio={meta.has_audio}"
        )

        shots, geoms, zone_mgr, ego_mgr = self._setup(input_path, meta, interactive=self.select_ego)

        cache = self._load_cache(input_path, meta)
        detector = None if cache is not None else ObjectDetector(
            model_name=self.model_name,
            conf_threshold=self.conf_threshold,
        )
        tracker = MultiObjectTracker(fps=meta.fps)
        risk_engine = RiskAnalysisEngine()
        renderer = VideoOverlayRenderer(meta.width, meta.height)

        exporter = VideoExporter(
            output_path=output_path,
            source_video_path=input_path,
            width=renderer.out_w,
            height=renderer.out_h,
            fps=meta.fps,
            preserve_audio=meta.has_audio,
        )
        shot_starts = {st: i for i, (st, _) in enumerate(shots)}
        ref_div: dict = {}
        max_shift = 0.0
        ego_frames = 0

        risk_sums: Dict[str, float] = {z: 0.0 for z in ZONE_NAMES}
        rec_counts: Dict[str, int] = {
            "LEFT": 0,
            "CENTER": 0,
            "RIGHT": 0,
            "NO SAFE PATH IDENTIFIED": 0,
        }
        seen_track_ids = set()
        veh_sum = 0
        ped_sum = 0
        obs_sum = 0
        scene_cuts = 0
        frames_done = 0

        for idx, frame in iter_video_frames(input_path):
            if max_frames is not None and idx >= max_frames:
                break

            if idx in shot_starts:
                is_cut = idx > 0
                if is_cut:
                    scene_cuts += 1
                tracker.reset()
                risk_engine.reset()
                ego_mgr.start_shot(shot_starts[idx], idx)

            all_dets = cache[idx] if cache is not None else self._detect(detector, frame, zone_mgr, idx)
            road_zones, tracks, ego, risk, risk_tracks = self._step(
                idx, frame, all_dets, zone_mgr, tracker, ego_mgr, risk_engine, meta)
            annotated = renderer.render(frame, road_zones, risk_tracks, risk, idx, meta.fps)
            exporter.write(annotated)

            # zone-stability verification: boundaries must not move within a shot
            sig = np.concatenate([road_zones.x_div1, road_zones.x_div2, road_zones.x_left, road_zones.x_right])
            sh = zone_mgr.shot_of(idx).shot_index
            if sh not in ref_div:
                ref_div[sh] = sig.copy()
            max_shift = max(max_shift, float(np.max(np.abs(sig - ref_div[sh]))))
            if ego is not None:
                ego_frames += 1

            for trk in tracks:
                seen_track_ids.add(trk.track_id)
            for z in ZONE_NAMES:
                risk_sums[z] += risk.zone_scores[z]
            rec_counts[risk.suggested_zone] = rec_counts.get(risk.suggested_zone, 0) + 1
            veh_sum += risk.total_vehicles
            ped_sum += risk.total_pedestrians
            obs_sum += risk.total_obstacles
            frames_done += 1

            if progress_interval > 0 and frames_done % progress_interval == 0:
                elapsed = time.time() - t_start
                rate = frames_done / max(0.1, elapsed)
                print(
                    f"[PROGRESS] Frame {frames_done}/{meta.frame_count} "
                    f"({rate:.2f} fps) | Scores L:{risk.zone_scores['LEFT']}% "
                    f"C:{risk.zone_scores['CENTER']}% R:{risk.zone_scores['RIGHT']}% | "
                    f"Rec: {risk.suggested_zone}"
                )

        final_path, audio_ok, enc_notes = exporter.finalize()
        total_time = time.time() - t_start
        denom = max(1, frames_done)

        summary = AnalysisSummary(
            input_video=str(input_path.resolve()),
            output_video=str(final_path.resolve()),
            resolution=f"{meta.width}x{meta.height}",
            fps=round(meta.fps, 3),
            duration_sec=round(meta.duration_sec, 3),
            frames_processed=frames_done,
            audio_preserved=audio_ok,
            encoder_notes=enc_notes,
            processing_time_sec=round(total_time, 2),
            scene_cuts_detected=scene_cuts,
            mean_zone_risks={z: round(risk_sums[z] / denom, 2) for z in ZONE_NAMES},
            recommendation_counts=rec_counts,
            unique_tracks_seen=len(seen_track_ids),
            mean_vehicles_per_frame=round(veh_sum / denom, 2),
            mean_pedestrians_per_frame=round(ped_sum / denom, 2),
            mean_obstacles_per_frame=round(obs_sum / denom, 2),
            shots=[
                {"shot": g.shot_index, "frames": [g.start_frame, g.end_frame - 1], "zone_source": g.source,
                 "ego": ego_mgr.shot_report.get(g.shot_index, {})}
                for g in geoms
            ],
            max_zone_boundary_shift_px_within_shot=round(max_shift, 3),
            ego_frames_tracked=ego_frames,
        )

        summary_json_path = final_path.with_name("analysis_summary.json")
        summary_json_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
        print(f"[DONE] Output saved to: {final_path}")
        print(f"[DONE] Summary saved to: {summary_json_path}")
        return summary
