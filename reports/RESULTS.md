# Measured results · 1 October 2026

## Setup

Two official MOT17 archival train videos, both 960×540 at 30 FPS, on Windows with Python 3.12.14, CPU PyTorch 2.14.1, Ultralytics 8.4.171 and YOLO11n pretrained weights. MOT17-09 has 525 frames; MOT17-02 has 600. Laptop CPU: Intel Core i7-14650HX. RTX 5050 hardware is available but **not used** for these measurements.

Line 09: vertical x=0.55, y=.35–.96. Line 02: horizontal y=.68, x=.15–.95. Both use default hysteresis .012, 3 confirmation observations and maximum identity gap .5 seconds. Scene 02 was kept as a separate camera evaluation. No detector fine-tuning was performed.

Event references are **GT-derived proxies** from annotated pedestrian box trajectories, not human-reviewed crossing labels. Event matching requires line/direction agreement, a timestamp difference ≤.75 seconds, and a normalized location difference ≤.1. Tracking uses the authors' TrackEval on train annotations with MOT17 preprocessing. See [protocol](../docs/DATA_AND_EVALUATION.md).

| Sequence / condition | Tracker | Event predictions / proxies | Proxy event F1 | HOTA | IDF1 | Processing FPS* |
|---|---|---:|---:|---:|---:|---:|
| 09 original | ByteTrack | 9 / 11 | 90.0% | 41.8 | 50.4 | 27.2 |
| 09 original, cached boxes | BoT-SORT | 9 / 11 | 90.0% | 42.4 | 50.7 | 93.9† |
| 09 brightness ×0.4 | ByteTrack | 9 / 11 | 90.0% | 43.4 | 52.4 | 20.2 |
| 09 Gaussian blur | ByteTrack | 9 / 11 | 90.0% | 39.7 | 48.0 | 24.0 |
| 09 every 5th detection dropped | ByteTrack | 9 / 11 | 90.0% | 35.5 | 46.3 | 30.3 |
| 09 ONNX CPU | ByteTrack | 9 / 11 | 90.0% | 41.6 | 48.9 | 29.5 |
| 02 original, separate camera | ByteTrack | 9 / 13 | 63.6% | 29.4 | 31.1 | 25.6 |

\* Processing FPS includes video decode, model inference, tracking, analytics, video overlay rendering and file writes. Initial model load and final H.264 encode are excluded. End-to-end seconds and p95 latencies appear in each JSON report.

† BoT-SORT uses **replayed detector boxes**; its 93.9 FPS excludes detection inference. It is useful to compare association results under identical boxes, not to claim a full-pipeline speedup.

## Findings

- **Generalization gap:** The same pretrained detector and event thresholds give 90.0% proxy event F1 on scene 09 and 63.6% on scene 02. TrackEval IDF1 also drops from 50.4 to 31.1. The harder scene reveals missed pedestrian detections and association problems; exact causes for each missed crossing need manual video review.
- **Tracking under corruption:** Blur reduces HOTA from 41.8 to 39.7. Empty detections every fifth frame reduce it to 35.5. Event F1 remains 90.0% on this short scene because the eleven line events do not span all tracking failures. Counting F1 alone would hide those losses.
- **Tracker comparator:** With the exact same detector boxes on scene 09, BoT-SORT HOTA is 42.4 versus ByteTrack's 41.8; event F1 is identical. A 0.6-point HOTA difference on one scene is not strong evidence of broad superiority.
- **Synthetic counter ablation:** Raw footpoint sign changes create 125 candidate crossings for a scripted scene with exactly two events (F1 3.1%). The confirmed event engine produces two (F1 100%). This validates the counting state machine under constructed jitter; it does not demonstrate real-world detector accuracy.
- **Real-scene counter ablation:** Scene 09: raw and confirmed both produce 9 events and 90% proxy F1. Scene 02: raw produces 20 events, 60.6% proxy F1; confirmed produces 9, 63.6% proxy F1. The confirmation policy trades some recall for fewer false crossings.
- **ONNX consistency:** On ten sampled frames with identical square preprocessing, every PyTorch box matches an ONNX box at IoU ≥0.95; the maximum observed coordinate difference is less than .001 pixel. The main pipeline uses each backend's default letterboxing, so end-to-end tracking metrics need not be numerically identical.

The brightness perturbation slightly improves some metrics on scene 09. This is an observation on one clip, **not** a claim that darkening usually helps.

## Evidence files

- [Seven condition summaries](experiments.json) and per-run JSON reports in this directory.
- [Counter ablation](counter_ablation.json).
- [ONNX parity samples](onnx_parity.json).
- [Asset URLs and checksums](assets.json).
- [Pinned Windows CPU environment](environment-windows-cpu.txt).

Real videos, model weights and full generated run artifacts are kept locally in ignored `data/`, `models/` and `runs/` directories. Reproduce them with [Quickstart](../docs/QUICKSTART.md).

## Practical limitation

The reference-event proxy uses bounding-box bottom centres; box jitter, occlusion, camera perspective and truncation can make it differ from an observer's crossing judgment. This prototype needs an independently annotated clip from the intended fixed camera before anyone can claim camera-specific counting accuracy or whole-building occupancy.
