# Research used and implementation choices

| Primary source | How it informed the project | Attribution boundary |
|---|---|---|
| [ByteTrack — Zhang et al., ECCV 2022](https://arxiv.org/abs/2110.06864), [author code](https://github.com/FoundationVision/ByteTrack) | Start with lightweight tracking that can associate low-score detections to existing tracks. Detector confidence stays at 0.1 rather than prematurely removing recovery candidates. | The implementation is supplied by Ultralytics. No claim to invent BYTE association or reproduce the paper's leaderboard numbers. |
| [BoT-SORT — Aharon et al., 2022](https://arxiv.org/abs/2206.14651), [author code](https://github.com/NirAharon/BoT-SORT) | Add an association/motion-compensation comparator using identical cached detections. ReID is disabled to keep compute bounded. | Integrated tracker; the study uses a small local clip, not the paper's training/evaluation setup. |
| [SORT — Bewley et al., ICIP 2016](https://arxiv.org/abs/1602.00763) | Keep detection and association measurable separately; detector quality can dominate downstream tracking. | Conceptual background; no third original tracker is claimed. |
| [HOTA — Luiten et al., IJCV 2020](https://arxiv.org/abs/2009.07736), [TrackEval](https://github.com/JonathonLuiten/TrackEval) | Report detection/association-aware tracking metrics alongside crossing metrics; counting accuracy alone hides identity problems. | Execute the authors' evaluator instead of labelling a custom overlap score HOTA. |
| [MOTChallenge — Dendorfer et al.](https://arxiv.org/abs/2010.07548), [MOT17 archive](https://motchallenge.net/data/MOT17/) | Use public annotated videos, correct the coordinate scale, audit scene overlap and preserve ignore preprocessing. | Downscaled archival train sequences; no official benchmark submission. |
| [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/), [YOLO11](https://docs.ultralytics.com/models/yolo11/) | Use a compact pretrained person detector, pinned tracker APIs and ONNX export. | Upstream models and weights; no training claim. |
| [Supervision LineZone](https://supervision.roboflow.com/latest/detection/tools/line_zone/) | Review established line-counting behavior and the need for track IDs and confirmation. | Footfall Lab's finite-segment state machine is locally implemented and tested; Supervision source is not copied. |

## Why this design

A more elaborate model does not automatically improve a laptop project. The starting system is small enough to profile, inspect and reproduce. The contribution is the engineering around known methods: crossing semantics, independent event evaluation, artifact provenance, failure review, comparison controls and a usable local interface.

The system is deliberately conservative about identity gaps. Guessing that two different IDs are the same person may conceal fragmentation while introducing false associations. The benchmark exposes those failures through IDF1 and HOTA; there is no blanket claim that temporal confirmation solves re-identification.
