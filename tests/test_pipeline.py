"""Unit and integration checks for the Autonomous Vehicle Risk Analysis modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import ZONE_NAMES
from src.risk_engine import RiskAnalysisEngine
from src.road_segmenter import RoadSegmenter, RoadZones
from src.tracker import Detection, MultiObjectTracker
from src.video_io import probe_video_metadata
from src.visualizer import VideoOverlayRenderer


def test_tracker_maintains_id_and_direction() -> None:
    tracker = MultiObjectTracker(fps=30.0)
    for step in range(6):
        y1 = 150 + step * 8
        det = Detection(
            bbox=(360, y1, 460, y1 + 90),
            class_name="Car",
            category="vehicle",
            confidence=0.88,
        )
        tracks = tracker.update([det], 848, 478)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].direction_label in ("APPROACHING", "MOVING")


def test_road_zones_assignment_and_risk_engine() -> None:
    y_vals = np.linspace(100, 440, 10)
    x_left = np.full(10, 200.0)
    x_right = np.full(10, 650.0)
    road_w = x_right - x_left
    x_div1 = x_left + road_w / 3.0
    x_div2 = x_left + 2.0 * road_w / 3.0

    polygons = {
        "LEFT": np.array([[200, 100], [350, 100], [350, 440], [200, 440]], dtype=np.int32),
        "CENTER": np.array([[350, 100], [500, 100], [500, 440], [350, 440]], dtype=np.int32),
        "RIGHT": np.array([[500, 100], [650, 100], [650, 440], [500, 440]], dtype=np.int32),
    }
    road_mask = np.zeros((478, 848), dtype=np.uint8)
    road_mask[100:440, 200:650] = 255
    zones = RoadZones(
        y_vals=y_vals,
        x_left=x_left,
        x_div1=x_div1,
        x_div2=x_div2,
        x_right=x_right,
        polygons=polygons,
        road_mask=road_mask,
        confidence=0.85,
        y_top=100,
        y_bot=440,
    )

    tracker = MultiObjectTracker(fps=30.0)
    dets = [
        Detection(bbox=(380, 280, 470, 380), class_name="Car", category="vehicle", confidence=0.90),
        Detection(bbox=(530, 300, 580, 400), class_name="Pedestrian", category="pedestrian", confidence=0.85),
    ]
    tracks = tracker.update(dets, 848, 478)
    engine = RiskAnalysisEngine()
    assessment = engine.evaluate(tracks, zones, 848, 478)

    assert set(assessment.zone_scores.keys()) == set(ZONE_NAMES)
    assert assessment.zone_scores["LEFT"] < assessment.zone_scores["CENTER"]
    assert assessment.zone_scores["LEFT"] < assessment.zone_scores["RIGHT"]
    assert assessment.suggested_zone == "LEFT"
    assert assessment.total_vehicles == 1
    assert assessment.total_pedestrians == 1

    renderer = VideoOverlayRenderer(848, 478)
    dummy_frame = np.zeros((478, 848, 3), dtype=np.uint8)
    rendered = renderer.render(dummy_frame, zones, tracks, assessment, 0, 30.0)
    assert rendered.shape == (renderer.out_h, renderer.out_w, 3)


def test_input_video_metadata() -> None:
    video_path = Path(__file__).resolve().parent.parent / "input" / "video.mp4"
    meta = probe_video_metadata(video_path)
    assert meta.width == 848
    assert meta.height == 478
    assert meta.frame_count == 1491
    assert meta.has_audio is True


def test_frozen_zones_are_identical_every_frame() -> None:
    from src.zones import ZoneManager, ShotGeometry

    corners = np.array([[340, 140], [510, 140], [680, 440], [100, 440]], dtype=float)
    mgr = ZoneManager([ShotGeometry(0, 0, 100, corners, "auto")], 848, 478)
    frame = np.zeros((478, 848, 3), dtype=np.uint8)
    first = mgr.zones_for_frame(0, frame)
    for i in range(1, 50):
        z = mgr.zones_for_frame(i, frame, [(300 + i, 200, 420 + i, 330)])  # moving vehicle
        assert np.array_equal(z.x_div1, first.x_div1) and np.array_equal(z.x_div2, first.x_div2)
        assert np.array_equal(z.x_left, first.x_left) and np.array_equal(z.x_right, first.x_right)
    # straight dividers: x is exactly linear in y
    t = (first.y_vals - first.y_vals[0]) / (first.y_vals[-1] - first.y_vals[0])
    lin = first.x_div1[0] + (first.x_div1[-1] - first.x_div1[0]) * t
    assert np.allclose(first.x_div1, lin)


def test_ego_selects_white_center_car_not_red_neighbour() -> None:
    from src.ego import EgoManager
    from src.zones import corners_to_roadzones

    zones = corners_to_roadzones(np.array([[340, 140], [510, 140], [680, 440], [100, 440]], dtype=float), 848, 478)
    frame = np.full((478, 848, 3), 110, dtype=np.uint8)
    frame[200:340, 340:480] = (225, 225, 225)   # white car body
    frame[180:290, 540:690] = (40, 40, 200)     # red car body (BGR)
    tracker = MultiObjectTracker(fps=30.0)
    ego_mgr = EgoManager()
    ego_mgr.start_shot(0, 0)
    ego = None
    for i in range(6):
        dets = [
            Detection((340, 200, 480, 340), "Car", "vehicle", 0.41),   # low confidence on purpose
            Detection((540, 180, 690, 290), "Car", "vehicle", 0.95),   # high confidence neighbour
        ]
        tracks = tracker.update(dets, 848, 478)
        ego = ego_mgr.update(i, frame, tracks, zones)
    assert ego is not None and ego.is_ego and ego.bbox[0] < 400
    assert sum(t.is_ego for t in tracks) == 1


def test_ego_identity_survives_track_id_change() -> None:
    from src.ego import EgoManager
    from src.zones import corners_to_roadzones

    zones = corners_to_roadzones(np.array([[340, 140], [510, 140], [680, 440], [100, 440]], dtype=float), 848, 478)
    frame = np.full((478, 848, 3), 110, dtype=np.uint8)
    frame[200:340, 340:480] = (225, 225, 225)
    tracker = MultiObjectTracker(fps=30.0)
    ego_mgr = EgoManager()
    ego_mgr.start_shot(0, 0)
    det = Detection((340, 200, 480, 340), "Car", "vehicle", 0.8)
    for i in range(4):
        ego = ego_mgr.update(i, frame, tracker.update([det], 848, 478), zones)
    assert ego is not None
    tracker.reset()  # numeric ID changes, car stays where it was
    tracks = tracker.update([Detection((344, 202, 484, 342), "Car", "vehicle", 0.5)], 848, 478)
    ego2 = ego_mgr.update(5, frame, tracks, zones)
    assert ego2 is not None and ego2.is_ego and ego2.ego_uid == "EGO-1"
