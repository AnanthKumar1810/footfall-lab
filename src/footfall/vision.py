"""Thin adapters to upstream YOLO and ByteTrack/BoT-SORT; tracking algorithms are not reimplemented."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from footfall.schema import Track

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
Path(".local").mkdir(exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".local").resolve()))


class Vision:
    def __init__(self, model, tracker, fps, device="cpu", imgsz=640, threads=4):
        import torch
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace

        from ultralytics import YOLO

        torch.set_num_threads(threads)
        cv2.setNumThreads(threads)
        if not Path(model).is_file():
            raise FileNotFoundError("Model missing. Run: footfall fetch yolo11n")
        if tracker not in {"bytetrack", "botsort"}:
            raise ValueError("Tracker must be bytetrack or botsort.")
        self.model = YOLO(str(model), task="detect")
        args = IterableSimpleNamespace(**YAML.load(Path(__file__).parent / "configs" / f"{tracker}.yaml"))
        args.track_buffer = max(1, round(args.track_buffer * fps / 30))
        self.tracker = (BYTETracker if tracker == "bytetrack" else BOTSORT)(args)
        self.device, self.imgsz = device, imgsz

    def reset(self):
        self.tracker.reset()

    def infer(self, frame, drop=False, cached_data=None):
        from ultralytics.engine.results import Boxes

        if cached_data is not None:
            boxes = Boxes(np.asarray(cached_data, dtype=np.float32).reshape(-1, 6), frame.shape[:2])
        elif drop:
            boxes = Boxes(np.empty((0, 6), dtype=np.float32), frame.shape[:2])
        else:
            result = self.model.predict(
                frame, classes=[0], conf=0.1, iou=0.7, imgsz=self.imgsz, device=self.device, verbose=False
            )[0]
            boxes = result.boxes.cpu().numpy()
        tracked = self.tracker.update(boxes, frame)
        tracks = [
            Track(track_id=int(row[4]), bbox=tuple(float(x) for x in row[:4]), confidence=float(row[5]))
            for row in tracked
        ]
        return tracks, boxes.data.tolist()


def load_mot_tracks(path, scale_x=1.0, scale_y=1.0):
    import csv
    from collections import defaultdict

    frames = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            frame, identity = int(float(row[0])), int(float(row[1]))
            x, y, w, h, score = map(float, row[2:7])
            frames[frame].append(
                Track(
                    track_id=identity,
                    bbox=((x - 1) * scale_x, (y - 1) * scale_y, (x - 1 + w) * scale_x, (y - 1 + h) * scale_y),
                    confidence=max(0, min(1, score)),
                )
            )
    return frames


def perturb(frame, effect):
    if effect == "dim":
        return np.clip(frame.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
    if effect == "blur":
        return cv2.GaussianBlur(frame, (11, 11), 3)
    return frame


def quality(frame, previous_hist=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (160, 90))
    hist = cv2.calcHist([small], [0], None, [32], [0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
    difference = (
        float(cv2.compareHist(previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        if previous_hist is not None
        else 0
    )
    return {
        "brightness": float(small.mean()),
        "sharpness": float(cv2.Laplacian(small, cv2.CV_64F).var()),
        "histogram_change": difference,
    }, hist
