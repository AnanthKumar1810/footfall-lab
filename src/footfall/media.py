"""Local media helpers. H.264 output is playable in modern browsers."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Video could not be opened.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or count <= 0 or w <= 0 or h <= 0:
            raise ValueError("Video must have a valid frame rate, frame count and dimensions.")
        if w * h > 3840 * 2160:
            raise ValueError("Video exceeds the supported 4K pixel budget; resize first.")
        return {"fps": fps, "frames": count, "width": w, "height": h, "duration_seconds": count / fps}
    finally:
        cap.release()


def browser_encode(source, target):
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if result.returncode:
        raise RuntimeError("Video encoding failed: " + result.stderr[-1000:])
    if not Path(target).is_file() or Path(target).stat().st_size == 0:
        raise RuntimeError("Video encoder produced no output.")
