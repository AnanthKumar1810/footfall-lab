"""Readable overlays and standalone HTML reports."""

from __future__ import annotations

import html
import json
from pathlib import Path

import cv2
import numpy as np


def annotate(frame, tracks, config, snapshot, flags):
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    def pixel(p):
        return int(p[0] * width), int(p[1] * height)

    overlay = canvas.copy()
    for zone in config.zones:
        polygon = np.array([pixel(p) for p in zone.points], dtype=np.int32)
        cv2.fillPoly(overlay, [polygon], (140, 91, 55))
        cv2.polylines(canvas, [polygon], True, (230, 169, 111), 2)
    canvas = cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0)
    for line in config.lines:
        cv2.arrowedLine(canvas, pixel(line.start), pixel(line.end), (113, 231, 126), 3, tipLength=0.025)
        cv2.putText(canvas, line.name, pixel(line.start), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (113, 231, 126), 2)
    for track in tracks:
        x1, y1, x2, y2 = [int(v) for v in track.bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (240, 207, 115), 2)
        cv2.circle(canvas, ((x1 + x2) // 2, y2), 4, (113, 231, 126), -1)
        cv2.putText(
            canvas,
            f"#{track.track_id} {track.confidence:.2f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 207, 115),
            1,
        )
    cv2.rectangle(canvas, (0, 0), (width, 54), (25, 25, 21), -1)
    incoming = sum(v["in"] for v in snapshot["counts"].values())
    outgoing = sum(v["out"] for v in snapshot["counts"].values())
    cv2.putText(
        canvas,
        f"FOOTFALL LAB   IN {incoming}   OUT {outgoing}   VISIBLE {len(tracks)}",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (224, 235, 229),
        2,
    )
    if flags:
        cv2.putText(
            canvas, " / ".join(flags), (16, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (88, 181, 255), 2
        )
    return canvas


def html_report(path, summary, evaluation=None):
    safe = html.escape(json.dumps(summary, indent=2))
    eval_html = "<p>No independent crossing labels supplied. Accuracy is not measured.</p>"
    if evaluation:
        eval_html = "<pre>" + html.escape(json.dumps(evaluation, indent=2)) + "</pre>"
    Path(path).write_text(
        """<!doctype html><meta charset="utf-8"><title>Footfall Lab · Run report</title>
<style>body{background:#0f1719;color:#e7eeec;font:16px system-ui;max-width:1000px;margin:60px auto;padding:20px}
h1{font-size:42px}pre{background:#182427;padding:24px;overflow:auto;border-radius:12px}a{color:#b5f5ad}
p{color:#acbdb9;line-height:1.6}video{width:100%;border-radius:16px}</style>
<p>FOOTFALL LAB / REPRODUCIBLE RUN</p><h1>Every crossing has evidence.</h1>
<video controls src="annotated.mp4"></video><p>Counts are directional line crossings.
Visible zone occupancy counts only currently observed tracks. An occupancy balance, if configured,
assumes known initial occupancy and complete coverage of every entrance/exit.</p>
<h2>Evaluation</h2>"""
        + eval_html
        + "<h2>Run manifest</h2><pre>"
        + safe
        + "</pre>",
        encoding="utf-8",
    )
