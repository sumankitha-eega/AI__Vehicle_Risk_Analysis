# AI-Based Autonomous Vehicle Risk Analysis and Safe Path Detection System

An academic computer-vision video analysis pipeline that processes driving/traffic video frame-by-frame, detects and tracks road participants, segments the visible road into **LEFT (Blue)**, **CENTER (Yellow)**, and **RIGHT (Green)** geometric zones, computes explainable heuristic zone risk scores (`0–100%`), and renders a real-time HUD overlay onto an annotated MP4 output video (with original audio preserved when supported).

> **Academic Disclaimer:** This is a research/academic video-analysis prototype only. Heuristic risk scores are **not** calibrated collision probabilities, and suggested lowest-risk zones are **not** guaranteed safe. Do not connect this system to real vehicle steering, acceleration, or braking actuators.

## Project Structure

```text
AI_Vehicle_Risk_Analysis/
├── input/                  # Place input video here (e.g., input/video.mp4)
├── output/                 # Annotated MP4 output & analysis_summary.json
├── models/                 # Pretrained YOLO weights (auto-downloaded)
├── src/
│   ├── config.py           # Classes, colors, risk weights, thresholds
│   ├── video_io.py         # Video metadata probing, reading, H.264 + audio muxing
│   ├── detector.py         # Pretrained YOLO11s detector + road surface hazard detector
│   ├── tracker.py          # Kalman + Hungarian multi-object tracker & kinematics
│   ├── road_segmenter.py   # Hybrid SegFormer-b0 + OpenCV adaptive road & 3-zone geometry
│   ├── risk_engine.py      # Explainable 0-100 zone risk scoring & candidate selection
│   ├── visualizer.py       # Autonomous-driving HUD overlay renderer
│   └── pipeline.py         # End-to-end frame-by-frame orchestrator & scene-cut handler
├── main.py                 # CLI entry point
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

Ensure `ffmpeg` / `ffprobe` are on `PATH` for H.264 encoding and original audio stream preservation.

## Usage

```bash
python main.py --input input/video.mp4 --output output/annotated_video.mp4
```

Optional flags:
- `--model yolo11s.pt` (YOLO weights)
- `--conf 0.28` (confidence threshold)
- `--no-semantic-prior` (disable SegFormer keyframe prior for faster pure-OpenCV road segmentation)
- `--no-hazards` (disable road-surface pothole/rut anomaly detection)

## Methodology & Known Limitations

- **Single-Camera Field of View:** When given a single-camera video, the system analyzes only the visible field of view and explicitly labels the HUD as `SINGLE-CAM FOV (VISIBLE VIEW ONLY)` without fabricating 360-degree unseen information.
- **Relative Pixel Kinematics:** Speed and approach indicators are estimated in image/pixel coordinates (`px/s` and bounding-box expansion rate) because monocular video without camera intrinsics/extrinsics does not yield calibrated metric distances.
- **Overhead / Top-Down Views:** COCO-pretrained YOLO models are predominantly trained on perspective views and may have lower recall on steep top-down bird's-eye segments.


## Update: ego vehicle and stable zones

* **Ego vehicle** (`src/ego.py`): the white car in the middle of the road is labelled `EGO AUTONOMOUS VEHICLE` (identity `EGO-1`, violet box). It is chosen per shot from position (CENTER zone), white body colour, size and multi-frame tracking continuity - never from a confidence value. If evidence is ambiguous nothing is labelled and the shot is reported as "NOT IDENTIFIED"; fix it with `python main.py --select-ego` (click the car) or `input/ego_selection.json`.
* **Stable zones** (`src/zones.py`): the video has 7 shots (hard cuts). Road geometry is computed once per shot before processing, from frames sampled across the shot, and is then frozen: straight edges, straight 1/3 dividers, identical on every frame. Detections, tracks and risk never touch it. `analysis_summary.json` reports `max_zone_boundary_shift_px_within_shot` (must be 0.0). Previews: `output/zone_preview/shot_N.jpg`. Override a shot with `input/zone_overrides.json`.
* `--zone-mode stabilized` is experimental (it drifted off the road on the hairpin shot in testing); keep the default `static`.
* Output layout: the original frame is untouched at native resolution; the info panel and banners are added around it, so the output is 1098x566.

## Validation gate (run before the final render)
`python main.py` now first runs a validation pass: detection + tracking + ego check over the whole video (no encoding), caches detections in `output/detections_cache.pkl`, and saves begin/middle/end preview frames of every shot to `output/preview/` with `validation_report.json`. If the ego car is not confirmed in a shot (never found, present <90% of frames, or position jumps), you are asked to click it; if still unconfirmed the run stops instead of labelling another car. Then the final video is rendered from the cached detections. Use `--validate-only` to stop after the preview.
# AI__Vehicle_Risk_Analysis
AI-Based autonomous vehicle risk analysis using computer vision and video processing
5d78f0bf7054728821d79d83671ea8296be57272
