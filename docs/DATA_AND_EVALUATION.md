# Data and evaluation protocol

## Public assets

`footfall fetch mot17-09 mot17-02 mot17-labels yolo11n` downloads two official MOT17 archival raw videos, the small annotations archive, and official YOLO11n weights. The exact URLs, sizes and SHA-256 hashes used for the shipped reports are in [assets.json](../reports/assets.json). No research video, raw ground truth or model weight is included in the Git repository.

The supplied archival videos are 960×540; source MOT annotations are 1920×1080. MOT17-09 contains 525 frames and MOT17-02 contains 600, both at 30 FPS. The evaluator checks frame count and FPS, then rescales predicted boxes into original annotation coordinates. The media are compressed/downscaled versions, so results are not comparable to full-resolution benchmark submissions.

MOT17 supplies the same scene with DPM, FRCNN and SDP detections. MOT16 also shares underlying scenes. `footfall check-split configs/splits.json` canonicalizes these aliases and rejects overlap. Development is scene 09; the separate evaluation scene is 02. This is a tiny camera split, not a representative deployment study. No fine-tuning was performed. Scene-specific line placement is configuration; thresholds were not tuned to maximize scene-02 scores.

## Three independent evidence levels

| Evidence | Purpose | Does not establish |
|---|---|---|
| Synthetic scripted trajectories | State-machine edge cases, known exact event times | Person detection or real-world accuracy |
| GT-derived crossing proxies | Repeatable event-level comparison using annotated pedestrian box trajectories | Human-reviewed foot crossings or operational entry/exit accuracy |
| TrackEval on MOT17 labels | HOTA, IDF1, MOTA and identity-switch analysis with benchmark preprocessing | Full benchmark/test leaderboard performance |

The manual review interface supports a fourth level: independently reviewed crossing labels for an entire clip. No such manual label set is asserted for the shipped real-video report.

## Event matching

Predicted and reference events must share line and direction. Default maximum timestamp error is 0.75 s. If a reference position is present, the normalized Euclidean distance must be ≤0.1. Hungarian assignment maximizes valid one-to-one matches, then minimizes time error. Duplicates cannot claim the same reference event.

Report precision, recall, F1, false positives, false negatives, timing error, total count error and directional count MAE in five-second bins. Matching tolerances are explicit. When there are no predictions and no reference events, precision/recall/F1 are undefined (`null`), not an invented 100%.

References carry source and analytics-config hashes. Evaluation rejects mismatched sources, geometry or duration.

## Proxy reference construction

`scripts/build_proxy_reference.py` reads consecutive marked pedestrian GT boxes, interpolates bottom-centre sign changes across a finite segment, and records GT identity and visibility. It does not call the production Counter, use predicted tracks, debounce events or discard difficult low-visibility people. Bounding-box jitter, truncation and occlusion can make these references imperfect; the label provenance remains `gt-derived-proxy`.

## Tracking metrics

`scripts/evaluate_mot.py` calls the authors' TrackEval at commit `12c8791b303e0a0b50f753af204249e622d0281a`. MOT17 preprocessing remains enabled so distractor/ignore handling is not replaced with a misleading homemade metric. Original 1-based coordinate conventions are preserved.

The upstream code uses removed NumPy aliases. The evaluator process supplies equivalent `np.float = float` and `np.int = int` aliases; metric formulas are unchanged. This compatibility shim is isolated to the evaluation script.

MOTChallenge currently hosts an archive; submission/evaluation is closed. These are **local results on labelled train sequences**, never official test submissions.

## Stress tests and export checks

- Low light: multiply pixel values by 0.4.
- Blur: 11×11 Gaussian kernel with sigma 3.
- Dropped detections: empty detector output every fifth frame; the tracker still advances for every frame.
- Tracker comparison: BoT-SORT consumes the same cached detections as ByteTrack.
- ONNX: export YOLO11n at 640, opset 17, CPU. The parity script compares ten sampled frames with identical square preprocessing. The main pipeline uses each backend's defaults, so full-run differences can include letterboxing.

All corruptions are controlled simulations, not evidence of robustness to every real camera defect. The synthetic fixture includes a deliberately difficult stationary jitter case; it is a regression case, not a random sample of deployment conditions.
