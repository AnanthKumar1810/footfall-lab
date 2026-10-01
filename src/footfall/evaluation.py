"""Event-level evaluation with one-to-one matching; no claims of official MOT scores."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from footfall.schema import ReferenceSet


def evaluate_events(
    predictions, reference: ReferenceSet, tolerance=0.75, spatial_tolerance=0.1, bin_seconds=5.0
):
    if tolerance <= 0 or spatial_tolerance <= 0 or bin_seconds <= 0:
        raise ValueError("Evaluation tolerances and bin size must be positive.")
    expected = [event.model_dump() for event in reference.events]
    if any(p["time_seconds"] < 0 or p["time_seconds"] > reference.duration_seconds for p in predictions):
        raise ValueError("Predicted events extend outside the annotated duration.")
    n, m = len(predictions), len(expected)
    # Invalid matches cost more than every valid match combined, maximizing cardinality first.
    cost = np.full((n, m), (min(n, m) + 1) * 10.0)
    for i, p in enumerate(predictions):
        for j, g in enumerate(expected):
            delta = abs(p["time_seconds"] - g["time_seconds"])
            spatial_ok = g["point"] is None or math.dist(p["point"], g["point"]) <= spatial_tolerance
            if (
                p["line"] == g["line"]
                and p["direction"] == g["direction"]
                and delta <= tolerance
                and spatial_ok
            ):
                cost[i, j] = delta / tolerance
    matches = []
    if n and m:
        rows, cols = linear_sum_assignment(cost)
        matches = [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] <= 1.0]
    tp = len(matches)
    precision, recall = (tp / n if n else None), (tp / m if m else None)
    f1 = 2 * tp / (n + m) if n + m else None
    matched_p, matched_g = {i for i, _ in matches}, {j for _, j in matches}
    bins = max(1, math.ceil(reference.duration_seconds / bin_seconds))
    keys = sorted({(e["line"], e["direction"]) for e in predictions + expected})
    errors = []
    for line, direction in keys:

        def histogram(events):
            return Counter(
                min(bins - 1, int(e["time_seconds"] / bin_seconds))
                for e in events
                if e["line"] == line and e["direction"] == direction
            )

        pcounts, gcounts = histogram(predictions), histogram(expected)
        errors.extend(abs(pcounts[i] - gcounts[i]) for i in range(bins))
    return {
        "provenance": reference.provenance,
        "reference_notes": reference.notes,
        "prediction_count": n,
        "reference_count": m,
        "true_positives": tp,
        "false_positives": n - tp,
        "false_negatives": m - tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "count_absolute_error": abs(n - m),
        "directional_bin_count_mae": float(np.mean(errors)) if errors else 0.0,
        "bin_seconds": bin_seconds,
        "time_tolerance_seconds": tolerance,
        "spatial_tolerance_normalized": spatial_tolerance,
        "mean_timing_error_seconds": float(
            np.mean([abs(predictions[i]["time_seconds"] - expected[j]["time_seconds"]) for i, j in matches])
        )
        if matches
        else None,
        "matches": [{"prediction": i, "reference": j} for i, j in matches],
        "unmatched_predictions": [i for i in range(n) if i not in matched_p],
        "unmatched_references": [i for i in range(m) if i not in matched_g],
    }


def validate_pair(summary, reference):
    if summary["source_sha256"] != reference.source_sha256:
        raise ValueError("Reference belongs to a different source file.")
    if summary["config_sha256"] != reference.config_sha256:
        raise ValueError("Reference belongs to a different line/zone configuration.")
    if abs(summary["duration_seconds"] - reference.duration_seconds) > 0.05:
        raise ValueError("Reference and run must cover the same full duration.")
