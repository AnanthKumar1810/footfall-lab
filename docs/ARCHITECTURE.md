# Architecture and design decisions

## Data path

```mermaid
flowchart LR
    A[Local video] --> B[OpenCV decode]
    B --> C[Optional controlled corruption]
    C --> D[YOLO11n person detection]
    D --> E[ByteTrack or BoT-SORT]
    E --> F[Finite-line crossing state]
    E --> G[Visible zones and observed dwell]
    F --> H[SQLite and JSONL event evidence]
    G --> H
    H --> I[H.264 replay and local dashboard]
    J[Independent annotations] --> K[One-to-one event evaluation]
    H --> K
    E --> L[MOT-format tracks]
    L --> M[Authors' TrackEval]
```

The offline pipeline and analytics engine work without the web server. The FastAPI service is a local, single-worker interface over the same pipeline. The frontend uses plain JavaScript and Canvas; there is no build tool, CDN, API key or paid service.

## What this repository implements

- Resolution-independent lines and simple polygon zones.
- A finite-segment crossing state machine, a deadband around the line, consecutive observation confirmation, and stale identity expiration.
- Bottom-centre anchors. This approximates ground contact; occluded or truncated bounding boxes can move that point substantially.
- Interpolated crossing timestamps plus separate confirmation timestamps. This prevents debounce delay from being mistaken for physical crossing time.
- Direction reversal, repeat trips and line endpoints. Walking around the extension of a finite line must not count.
- No event on initial appearance; the track must establish a side.
- Gap handling: short identity gaps retain a stable side but interrupt the confirmation streak; long gaps discard the state. Unknown identities are never stitched using guessed person identity.
- Visible-zone counts and conservative observed dwell. Missing observations reset contiguous dwell; unobserved time is not silently included.
- Optional occupancy balance for one fully monitored entrance. Initial occupancy is required. Negative balance is exposed as an inconsistency, never silently clamped to zero.
- Source/config/model/code hashes, runtime versions, structured events, frame metrics and browser-playable exports.
- One active web job, progress, cooperative cancellation and interrupted-run marking after restart.
- SQLite primary keys make repeated event inserts idempotent. An interrupted video job is restarted as a new run; tracker-state recovery is **not** claimed.

## What is integrated

YOLO detection and ByteTrack/BoT-SORT are upstream Ultralytics implementations, not original models or original tracking research. TrackEval is the authors' implementation of tracking metrics. See [research references](RESEARCH.md) and [third-party notices](../THIRD_PARTY_NOTICES.md).

The detection cache contains raw detector boxes. Replaying identical boxes isolates differences between tracker associations. The cache validates source, model, resolution, frame rate, effect and frame order. Cache replay timing excludes detector computation and must never be compared directly with full inference FPS.

## Timing and resource boundaries

Video is decoded frame-by-frame. Frames and predictions are written incrementally. Analytics state is expired; event summaries and latency samples remain in memory proportional to clip length. This is suitable for short offline clips, not an indefinitely running CCTV service. The API accepts videos up to 512 MB and up to a 4K pixel budget. Use the CLI for controlled larger jobs.

Reported loop FPS includes decode, inference/tracking, analytics, overlay rendering and artifact writes. It excludes initial model load and final H.264 transcode; a separate end-to-end duration includes them. First-frame inference is included. CPU RSS is sampled every ten frames, not an exact allocator peak.

## Quality flags

Brightness and Laplacian variance are diagnostic heuristics, not calibrated reliability probabilities. Histogram change can trigger identity-state reset; it is a simple scene-change heuristic and may miss camera movement or react to large illumination changes. A quality flag does not make an incorrect count correct.

## Boundaries

Fixed-camera, recorded, approximately constant-frame-rate videos; no face recognition, demographic inference, person re-identification across cameras, RTSP reconnection, unattended public service, guaranteed real-time rate, training-from-scratch claim, or business ROI claim. BoT-SORT's motion compensation does not make a screen-fixed counting line suitable for a moving camera.

Before deployment: collect independent crossing labels for the actual camera, set a stable line where feet are visible, measure error across crowding and lighting conditions, and review data retention requirements.
