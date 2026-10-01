"""Compare PyTorch and ONNX detector boxes on sampled real frames at identical square preprocessing."""

import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from footfall.io import write_json
from footfall.vision import Vision


def iou_matrix(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    intersection = np.maximum(hi - lo, 0).prod(2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return intersection / (area_a[:, None] + area_b[None, :] - intersection + 1e-9)


if __name__ == "__main__":
    pt = Vision("models/yolo11n.pt", "bytetrack", 30)
    onnx = Vision("models/yolo11n.onnx", "bytetrack", 30)
    cap = cv2.VideoCapture("data/mot17/MOT17-09.mp4")
    rows = []
    for frame_index in [1, 60, 120, 180, 240, 300, 360, 420, 480, 525]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index - 1)
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Failed to decode parity sample.")
        a = (
            pt.model.predict(
                frame, classes=[0], conf=0.1, iou=0.7, imgsz=640, rect=False, device="cpu", verbose=False
            )[0]
            .boxes.data.cpu()
            .numpy()
        )
        b = (
            onnx.model.predict(
                frame, classes=[0], conf=0.1, iou=0.7, imgsz=640, rect=False, device="cpu", verbose=False
            )[0]
            .boxes.data.cpu()
            .numpy()
        )
        if len(a) and len(b):
            matrix = iou_matrix(a, b)
            i, j = linear_sum_assignment(1 - matrix)
            good = matrix[i, j] >= 0.95
            matched = int(good.sum())
            delta = float(np.max(np.abs(a[i[good], :4] - b[j[good], :4]))) if matched else None
        else:
            matched = 0
            delta = None
        rows.append(
            {
                "frame": frame_index,
                "pytorch_boxes": len(a),
                "onnx_boxes": len(b),
                "matched_iou_ge_095": matched,
                "max_coordinate_delta_px": delta,
            }
        )
    cap.release()
    report = {
        "scope": "10 sampled MOT17-09 frames, identical square preprocessing, CPU",
        "notes": "Checks exported detector consistency, not ground-truth accuracy. Main pipeline uses backend defaults.",
        "frames": rows,
    }
    write_json("reports/onnx_parity.json", report)
    print(json.dumps(report, indent=2))
