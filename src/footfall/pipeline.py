"""Bounded-memory, cancellable offline video processing with auditable artifacts."""

from __future__ import annotations

import csv
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import psutil

from footfall.counting import Counter
from footfall.io import EventStore, canonical, code_hash, config_hash, environment, file_hash, write_json
from footfall.media import browser_encode, video_info
from footfall.render import annotate, html_report
from footfall.vision import Vision, load_mot_tracks, perturb, quality


class Cancelled(RuntimeError):
    pass


def run_video(
    source,
    output,
    config,
    *,
    model="models/yolo11n.pt",
    tracker="bytetrack",
    device="cpu",
    imgsz=640,
    threads=4,
    tracks_path=None,
    effect="none",
    max_frames=None,
    detection_cache=None,
    cancel=None,
    progress=None,
):
    source, output, model = Path(source), Path(output), Path(model)
    if effect not in {"none", "dim", "blur", "drop"}:
        raise ValueError("Unknown stress condition.")
    if imgsz < 160 or imgsz > 1536 or imgsz % 32:
        raise ValueError("Image size must be a multiple of 32 between 160 and 1536.")
    if threads < 1 or threads > 32 or (max_frames is not None and max_frames < 1):
        raise ValueError("Invalid resource limits.")
    if tracks_path and (detection_cache or effect != "none"):
        raise ValueError("Track replay is analytics-only; image effects and detection caches do not apply.")
    if (output / "summary.json").exists() or (output / "events.jsonl").exists():
        raise FileExistsError("Run directory already contains results; use a new output directory.")
    info = video_info(source)
    frames_expected = min(info["frames"], max_frames) if max_frames else info["frames"]
    output.mkdir(parents=True, exist_ok=True)
    run_id = output.name or uuid.uuid4().hex
    source_digest = file_hash(source)
    write_json(output / "config.json", config.model_dump())
    write_json(output / "status.json", {"status": "running", "frame": 0, "total_frames": frames_expected})
    start = time.perf_counter()
    counter = Counter(config, run_id)
    cap, writer, store, vision, cache_handle = None, None, None, None, None
    try:
        provided_tracks = load_mot_tracks(tracks_path) if tracks_path else None
        vision = None if tracks_path else Vision(model, tracker, info["fps"], device, imgsz, threads)
        metadata = {
            "source_sha256": source_digest,
            "model_sha256": file_hash(model) if not tracks_path else None,
            "effect": effect,
            "imgsz": imgsz,
            "width": info["width"],
            "height": info["height"],
            "fps": info["fps"],
            "format_version": 1,
        }
        if detection_cache:
            cache_handle = Path(detection_cache).open(encoding="utf-8")
            if json.loads(next(cache_handle))["metadata"] != metadata:
                raise ValueError(
                    "Detection cache does not match source, model, effect, image size or version."
                )
        cap = cv2.VideoCapture(str(source))
        raw_video = output / "_encoding.mp4"
        writer = cv2.VideoWriter(
            str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), info["fps"], (info["width"], info["height"])
        )
        if not writer.isOpened():
            raise RuntimeError("Cannot create annotated video.")
        store = EventStore(output / "events.sqlite")
        latencies, processing_times, events_all, quality_counts = [], [], [], {}
        previous_hist, last_quality = None, {}
        peak_rss, count, scene_resets = 0, 0, 0
        decode_start = time.perf_counter()
        with (
            (output / "events.jsonl").open("w", encoding="utf-8") as event_file,
            (output / "frames.jsonl").open("w", encoding="utf-8") as frame_file,
            (output / "tracks.txt").open("w", newline="", encoding="utf-8") as track_file,
            (output / "detections.jsonl").open("w", encoding="utf-8") as detection_file,
        ):
            mot = csv.writer(track_file)
            detection_file.write(canonical({"metadata": metadata}) + "\n")
            for frame_index in range(1, frames_expected + 1):
                if cancel is not None and cancel.is_set():
                    raise Cancelled("Run cancelled; partial artifacts retained, no completed summary.")
                frame_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(
                        f"Video decode ended at frame {frame_index - 1}; expected {frames_expected}."
                    )
                frame = perturb(frame, effect)
                flags = []
                if frame_index == 1 or frame_index % config.quality_stride == 0:
                    last_quality, current_hist = quality(frame, previous_hist)
                    if last_quality["histogram_change"] > config.scene_cut_threshold:
                        counter.reset_tracks()
                        if vision:
                            vision.reset()
                        scene_resets += 1
                        flags.append("scene-change: tracking reset")
                    previous_hist = current_hist
                if last_quality.get("brightness", 255) < 35:
                    flags.append("low-light")
                if last_quality.get("sharpness", 255) < 20:
                    flags.append("low-texture-or-blur")
                t0 = time.perf_counter()
                if provided_tracks is not None:
                    tracks, detections = provided_tracks.get(frame_index, []), []
                else:
                    cached_data = None
                    if cache_handle:
                        row = json.loads(next(cache_handle))
                        if row["frame"] != frame_index:
                            raise ValueError("Detection cache frame sequence is incomplete.")
                        cached_data = row["detections"]
                    tracks, detections = vision.infer(
                        frame, drop=(effect == "drop" and frame_index % 5 == 0), cached_data=cached_data
                    )
                inference_ms = (time.perf_counter() - t0) * 1000
                latencies.append(inference_ms)
                events, snapshot = counter.step(
                    frame_index, (frame_index - 1) / info["fps"], tracks, info["width"], info["height"]
                )
                for flag in flags:
                    quality_counts[flag] = quality_counts.get(flag, 0) + 1
                snapshot.update(
                    {"quality": last_quality, "flags": flags, "inference_tracking_ms": inference_ms}
                )
                store.append(events)
                for event in events:
                    item = event.model_dump()
                    events_all.append(item)
                    event_file.write(canonical(item) + "\n")
                frame_file.write(canonical(snapshot) + "\n")
                detection_file.write(canonical({"frame": frame_index, "detections": detections}) + "\n")
                for track in tracks:
                    x1, y1, x2, y2 = track.bbox
                    # MOT benchmark coordinates are 1-based; internal/video coordinates are 0-based.
                    mot.writerow(
                        [
                            frame_index,
                            track.track_id,
                            x1 + 1,
                            y1 + 1,
                            x2 - x1,
                            y2 - y1,
                            track.confidence,
                            -1,
                            -1,
                            -1,
                        ]
                    )
                rendered = annotate(frame, tracks, config, snapshot, flags)
                writer.write(rendered)
                if frame_index == 1:
                    cv2.imwrite(str(output / "preview.jpg"), rendered)
                processing_times.append((time.perf_counter() - frame_start) * 1000)
                count = frame_index
                if frame_index % 10 == 0 or frame_index == frames_expected:
                    peak_rss = max(peak_rss, psutil.Process().memory_info().rss)
                    status = {
                        "status": "running",
                        "frame": count,
                        "total_frames": frames_expected,
                        "snapshot": snapshot,
                    }
                    write_json(output / "status.json", status)
                    event_file.flush()
                    frame_file.flush()
                    if progress:
                        progress(status)
        loop_seconds = time.perf_counter() - decode_start
        writer.release()
        writer = None
        cap.release()
        cap = None
        store.close()
        store = None
        if cancel is not None and cancel.is_set():
            raise Cancelled("Run cancelled before video export.")
        write_json(
            output / "status.json", {"status": "encoding", "frame": count, "total_frames": frames_expected}
        )
        browser_encode(raw_video, output / "annotated.mp4")
        raw_video.unlink()
        with (output / "events.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = [
                "event_id",
                "line",
                "track_id",
                "direction",
                "frame",
                "time_seconds",
                "confirmed_at",
                "confidence",
            ]
            exporter = csv.DictWriter(handle, fields, extrasaction="ignore")
            exporter.writeheader()
            exporter.writerows(events_all)
        summary = {
            "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_name": source.name,
            "code_sha256": code_hash(),
            "tracker_config_sha256": file_hash(Path(__file__).parent / "configs" / f"{tracker}.yaml")
            if vision
            else None,
            "source_sha256": source_digest,
            "config_sha256": config_hash(config),
            "mode": "provided-track-analytics" if tracks_path else "detector-and-tracker",
            "model": None if tracks_path else model.name,
            "model_sha256": metadata["model_sha256"],
            "tracker": None if tracks_path else tracker,
            "device_requested": device,
            "detection_cache_used": bool(detection_cache),
            "effect": effect,
            "imgsz": imgsz,
            "threads": threads,
            "source": info,
            "frames_processed": count,
            "duration_seconds": count / info["fps"],
            "counts": snapshot["counts"],
            "net_flow": snapshot["net_flow"],
            "occupancy_balance": snapshot["occupancy_balance"],
            "occupancy_warning": snapshot["occupancy_warning"],
            "scene_resets": scene_resets,
            "quality_flagged_frames": quality_counts,
            "event_count": len(events_all),
            "loop_fps_including_render_and_writes": count / loop_seconds,
            "inference_tracking_ms_mean": float(np.mean(latencies)),
            "inference_tracking_ms_p95": float(np.percentile(latencies, 95)),
            "frame_processing_ms_p95": float(np.percentile(processing_times, 95)),
            "end_to_end_seconds_including_load_and_encode": time.perf_counter() - start,
            "peak_process_rss_mb_sampled": peak_rss / 1024**2,
            "environment": environment(),
            "accuracy_evaluated": False,
        }
        write_json(output / "summary.json", summary)
        html_report(output / "report.html", summary)
        write_json(
            output / "status.json",
            {"status": "completed", "frame": count, "total_frames": frames_expected, "snapshot": snapshot},
        )
        return summary
    except BaseException as error:
        state = "cancelled" if isinstance(error, Cancelled) else "failed"
        write_json(output / "status.json", {"status": state, "error": str(error)})
        raise
    finally:
        if cap:
            cap.release()
        if writer:
            writer.release()
        if store:
            store.close()
        if cache_handle:
            cache_handle.close()
