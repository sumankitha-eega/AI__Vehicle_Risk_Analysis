"""Video I/O utilities: metadata extraction, frame reading, MP4 encoding, and audio preservation."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

from .config import SUPPORTED_EXTENSIONS


@dataclass(frozen=True)
class VideoMetadata:
    """Container for input video properties."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    has_audio: bool
    codec: str


def probe_video_metadata(video_path: Path) -> VideoMetadata:
    """Read resolution, FPS, frame count, duration, and audio stream availability."""
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if video_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{video_path.suffix}'. Supported: {SUPPORTED_EXTENSIONS}"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join([chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]).strip("\x00")
    cap.release()

    if fps <= 0 or fps > 240:
        fps = 30.0
    duration_sec = (frame_count / fps) if frame_count > 0 else 0.0
    has_audio = False

    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info = json.loads(proc.stdout)
                streams = info.get("streams", [])
                for stream in streams:
                    if stream.get("codec_type") == "audio":
                        has_audio = True
                    elif stream.get("codec_type") == "video":
                        codec = stream.get("codec_name", codec)
                fmt_dur = info.get("format", {}).get("duration")
                if fmt_dur is not None:
                    duration_sec = float(fmt_dur)
        except (subprocess.SubprocessError, json.JSONDecodeError, ValueError):
            pass

    return VideoMetadata(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration_sec,
        has_audio=has_audio,
        codec=codec or "unknown",
    )


def iter_video_frames(video_path: Path) -> Generator[Tuple[int, np.ndarray], None, None]:
    """Yield (frame_index, BGR_frame) sequentially for every frame in the video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for reading: {video_path}")

    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


class VideoExporter:
    """Writes processed frames and finalizes MP4 output with H.264 + original audio."""

    def __init__(
        self,
        output_path: Path,
        source_video_path: Path,
        width: int,
        height: int,
        fps: float,
        preserve_audio: bool = True,
    ) -> None:
        self.output_path = output_path
        self.source_video_path = source_video_path
        self.width = width
        self.height = height
        self.fps = fps
        self.preserve_audio = preserve_audio

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._temp_video_path = self.output_path.with_name(
            f".tmp_{self.output_path.stem}_raw.mp4"
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            str(self._temp_video_path), fourcc, float(fps), (width, height)
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Could not initialize VideoWriter at {self._temp_video_path}")
        self.frames_written = 0

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        self._writer.write(frame)
        self.frames_written += 1

    def finalize(self) -> Tuple[Path, bool, str]:
        """Release writer, transcode to H.264 MP4, and mux original audio if available.

        Returns:
            (final_path, audio_preserved, encoder_notes)
        """
        self._writer.release()

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            shutil.move(str(self._temp_video_path), str(self.output_path))
            return self.output_path, False, "ffmpeg unavailable; saved mp4v without audio muxing"

        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(self._temp_video_path),
        ]
        if self.preserve_audio:
            cmd.extend(["-i", str(self.source_video_path)])

        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
            ]
        )

        audio_mapped = False
        if self.preserve_audio:
            cmd.extend(["-map", "1:a:0?", "-c:a", "aac", "-b:a", "128k", "-shortest"])
            audio_mapped = True

        cmd.extend(["-movflags", "+faststart", str(self.output_path)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and self.output_path.exists():
            try:
                self._temp_video_path.unlink(missing_ok=True)
            except OSError:
                pass
            # Verify whether output actually has an audio stream
            audio_present = False
            if audio_mapped:
                ffprobe_bin = shutil.which("ffprobe")
                if ffprobe_bin:
                    p2 = subprocess.run(
                        [
                            ffprobe_bin,
                            "-v",
                            "quiet",
                            "-select_streams",
                            "a",
                            "-show_entries",
                            "stream=codec_type",
                            "-of",
                            "csv=p=0",
                            str(self.output_path),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    audio_present = "audio" in p2.stdout
            return self.output_path, audio_present, "libx264 + ffmpeg audio mux"

        # Fallback if H.264/audio mux fails
        shutil.move(str(self._temp_video_path), str(self.output_path))
        return (
            self.output_path,
            False,
            f"ffmpeg mux failed (code {proc.returncode}); fell back to mp4v",
        )
