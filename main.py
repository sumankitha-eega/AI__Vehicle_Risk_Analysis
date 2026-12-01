"""CLI entry point for AI-Based Autonomous Vehicle Risk Analysis & Safe Path Detection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from src.config import DEFAULT_CONF_THRESHOLD, DEFAULT_YOLO_MODEL, INPUT_DIR, OUTPUT_DIR, SUPPORTED_EXTENSIONS
from src.pipeline import VideoRiskPipeline


def _resolve_default_input() -> Path:
    """Locate the user's video inside input/ (supports .mp4, .avi, .mov)."""
    for ext in SUPPORTED_EXTENSIONS:
        candidate = INPUT_DIR / f"video{ext}"
        if candidate.exists():
            return candidate
    for p in sorted(INPUT_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            return p
    raise FileNotFoundError(
        f"No supported input video ({SUPPORTED_EXTENSIONS}) found in {INPUT_DIR}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-Based Autonomous Vehicle Risk Analysis & Safe Path Detection"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to input video (defaults to input/video.*).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "annotated_video.mp4",
        help="Path for annotated MP4 output video.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_YOLO_MODEL,
        help="YOLO model filename or path (default: yolo11s.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help="YOLO confidence threshold (default: 0.28).",
    )
    parser.add_argument(
        "--no-semantic-prior",
        action="store_true",
        help="Disable SegFormer semantic road prior (use pure OpenCV road segmentation).",
    )
    parser.add_argument(
        "--no-hazards",
        action="store_true",
        help="Disable CV surface road-hazard (pothole/rut) detection.",
    )
    parser.add_argument(
        "--select-ego",
        action="store_true",
        help="Interactively click the ego car at the start of each shot (saved to input/ego_selection.json).",
    )
    parser.add_argument(
        "--zone-mode",
        choices=["static", "stabilized"],
        default="static",
        help="static = frozen zones (default, recommended); stabilized = experimental rigid shift.",
    )
    parser.add_argument("--validate-only", action="store_true",
                        help="Only run the preview/validation pass (no final video).")
    parser.add_argument("--skip-validation", action="store_true",
                        help="Render without the preview/validation gate (not recommended).")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit for quick debugging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path: Path = args.input if args.input is not None else _resolve_default_input()
    output_path: Path = args.output

    pipeline = VideoRiskPipeline(
        model_name=args.model,
        conf_threshold=args.conf,
        use_semantic_prior=not args.no_semantic_prior,
        detect_hazards=not args.no_hazards,
        zone_mode=args.zone_mode,
        select_ego=args.select_ego,
    )
    if not args.skip_validation:
        preview_dir = OUTPUT_DIR / "preview"
        report = pipeline.validate(input_path, preview_dir, max_frames=args.max_frames)
        if not report["all_ok"] and sys.stdin.isatty():
            print(f"[ACTION] Ego identity not confirmed in shots {report['failed_shots']}. "
                  "Click the white ego car in each of these shots.")
            pipeline._manual_fix(input_path, report["failed_shots"])
            report = pipeline.validate(input_path, preview_dir, max_frames=args.max_frames)
        print(f"[PREVIEW] Preview frames and report: {preview_dir}")
        if not report["all_ok"]:
            print(f"[STOP] Ego still not confirmed in shots {report['failed_shots']}. "
                  "Fix with: python main.py --select-ego   (or edit input/ego_selection.json), then re-run. "
                  "Use --skip-validation to render anyway.")
            sys.exit(2)
        if args.validate_only:
            return
    summary = pipeline.run(
        input_path=input_path,
        output_path=output_path,
        max_frames=args.max_frames,
    )
    print(
        f"[SUMMARY] Processed {summary.frames_processed} frames in "
        f"{summary.processing_time_sec:.2f}s | Audio preserved={summary.audio_preserved} | "
        f"Unique tracks={summary.unique_tracks_seen}"
    )


if __name__ == "__main__":
    main()
