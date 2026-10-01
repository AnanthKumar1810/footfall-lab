# Presenting the project honestly

## Project title

**Footfall Lab — Auditable Video Analytics and Reliability Evaluation**

## Resume bullets

- Built a local pedestrian analytics application using Python, YOLO11n, ByteTrack/BoT-SORT, OpenCV and FastAPI, with directional crossing counts, polygon zones, event review and SQLite/CSV evidence exports.
- Implemented a gap-aware finite-line state machine with hysteresis and temporal confirmation; evaluated two public MOT17 scenes using event-level reference proxies and the authors' TrackEval implementation.
- Added controlled lighting, blur and dropped-detection experiments, cached-detection tracker comparisons, ONNX export/parity checks, automated tests and reproducible run manifests.

Use the measured performance numbers in [RESULTS.md](../reports/RESULTS.md) only with their CPU, resolution, scene and timing scope. Do not call proxy event F1 overall model accuracy. Do not describe synthetic F1 as real-video accuracy.

## Three-minute demo

1. Open a completed real-video run and state which public sequence it uses.
2. Explain the line's direction and show an event jumping to the evidence timestamp.
3. Compare the two camera scenes. Show the lower result as well as the better one.
4. Show why a jittering track creates false counts in the naive baseline, then show the confirmed counter's output.
5. Open the independent annotation screen, the run manifest, and the tracking metrics.
6. Explain one next experiment: collect human-reviewed crossing labels and improve crowded-scene detection before deployment.

## Questions to prepare for

**Why not count detections?** The same person appears in many frames. A track establishes identity within the clip; the state machine emits only a confirmed change across a finite line.

**Why a deadband?** Bounding boxes wobble. The anchor must clear a margin and remain on the new side before a count is confirmed.

**Does this solve ID switches?** No. It avoids some counting errors, but association failures remain. HOTA and IDF1 reveal those limitations.

**What does the 90% figure mean?** A run on scene 09 matched nine of eleven GT-derived crossing proxy events with no unmatched predictions under specified time/position tolerances. It is neither human-reviewed deployment accuracy nor an official benchmark score. Check the final report before quoting exact values.

**What did you train?** No custom detector was trained. The project integrates pretrained weights and contributes analytics, evaluation, reliability tests and application engineering.

**What did you personally do?** Review the code, run the tests, reproduce a result, annotate a clip and explain your own changes. Development was AI-assisted; do not claim to have independently authored upstream algorithms or experiments you cannot explain.

**Can it be deployed tomorrow?** It can run locally on recorded videos. A deployment needs camera-specific independent labels, calibrated operating thresholds and operational requirements beyond this prototype.
