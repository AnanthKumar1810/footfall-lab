# Footfall Lab

## Review the project

Review where and when a pedestrian crossing was counted.

**Try it.** Start with the synthetic demo screenshot and its setup in the README. Use the local dashboard to inspect the event timestamp, review a crossing and download the run artifacts.

For a browser-only walkthrough, clone or download the repository and open [`review/index.html`](review/index.html). The example cases require no account or API key.

A local video analytics system for **auditable pedestrian crossing counts**. It combines a pretrained person detector, multi-object tracking, a tested finite-line event engine, a browser review interface, and repeatable evaluation on public video.

![Synthetic demo preview](docs/demo-preview.jpg)

The useful question is not only “how many people?” It is “which crossing, at what time, from which track, under which conditions, and how much should we trust it?” Each run preserves event timestamps, configuration and source hashes, frame-level data, tracks, annotated playback and a machine-readable report.

## What it does

- Counts **IN / OUT crossings** on a finite line using footpoint trajectories, a deadband and confirmation frames. Turns and edge-of-line movement are tested.
- Shows **currently visible people in polygon zones** and contiguous observed dwell. A building occupancy balance is optional and requires a known initial occupancy and complete doorway coverage.
- Uses pinned [Ultralytics](https://docs.ultralytics.com/modes/track/) YOLO11n + ByteTrack or BoT-SORT. ONNX export and CPU inference are supported.
- Provides a **local dashboard** for line/zone setup, video analysis, event playback, independent reference marking, and artifact downloads.
- Evaluates crossings using one-to-one event matching and tracking using the authors' [TrackEval](https://github.com/JonathonLuiten/TrackEval) code.
- Runs synthetic regression cases and controlled blur, low-light and dropped-detection experiments.

## Run it on this laptop

Double-click [launch.cmd](launch.cmd), then open http://127.0.0.1:8765. The local environment, public sample clips, pretrained model and example results are already present in this checkout. Keep the terminal open while using the dashboard.

For a fresh checkout, follow [the setup guide](docs/QUICKSTART.md). The repository intentionally excludes downloaded videos, model weights, virtual environments and run output. The lightweight `footfall demo` works with synthetic tracks after installing the core package. The real-video pipeline needs the optional vision dependencies and pretrained model.

## Measured results

The two archival [MOT17](https://motchallenge.net/data/MOT17/) train scenes were processed at 960×540 with a pretrained YOLO11n detector on this laptop's CPU. Scene 09 produced 9 crossing predictions against 11 annotation-derived reference events (event F1 **90.0%**, 27.2 processing FPS). The separate scene 02 produced 9 against 13 proxies (event F1 **63.6%**, 25.6 processing FPS). Reference crossings are inferred from annotated bounding-box trajectories and have **not** been independently human-reviewed. The numbers are local experiment results, not official MOTChallenge test scores or deployment accuracy.

See [complete results, the failure analysis and timing scope](reports/RESULTS.md). The project includes seven run manifests, HOTA/IDF1/MOTA results, a raw-counter ablation and a sampled ONNX parity check. The code and reports expose the harder scene's weak result rather than hiding it.

## Quick commands

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\footfall.exe serve
.\.venv\Scripts\footfall.exe run --source data/mot17/MOT17-09.mp4 --config configs/mot17-09.json --output runs/new-run
```

Each run needs a new output directory. The dashboard binds to local loopback; it is an offline analysis tool for recordings, not a production CCTV deployment.

## Where to look

- [Architecture and operational boundaries](docs/ARCHITECTURE.md)
- [Dataset and evaluation protocol](docs/DATA_AND_EVALUATION.md)
- [Research references and attribution](docs/RESEARCH.md)
- [Resume wording and interview demo](docs/INTERVIEW_AND_RESUME.md)
- [Third-party licenses](THIRD_PARTY_NOTICES.md)

This project was developed with AI assistance. Upstream detector/tracker code is credited, and original contribution is the analytics, evaluation, experiment design and local application.
