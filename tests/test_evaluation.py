import pytest

from footfall.evaluation import evaluate_events, validate_pair
from footfall.schema import ReferenceSet


def event(time, direction="in", point=(0.5, 0.5)):
    return dict(line="door", direction=direction, time_seconds=time, point=point)


def reference(events):
    return ReferenceSet(
        provenance="human-reviewed",
        source_sha256="source",
        config_sha256="config",
        duration_seconds=10,
        events=events,
    )


def test_duplicate_predictions_cannot_match_one_label_twice():
    m = evaluate_events([event(1), event(1.1)], reference([event(1)]))
    assert (m["true_positives"], m["false_positives"], m["false_negatives"]) == (1, 1, 0)


def test_global_matching_maximizes_valid_matches():
    m = evaluate_events([event(0.6), event(1.2)], reference([event(0), event(0.8)]), tolerance=0.65)
    assert m["true_positives"] == 2


@pytest.mark.parametrize("prediction", [event(1, "out"), event(1, point=(0.1, 0.1)), event(4)])
def test_wrong_direction_location_or_time_rejected(prediction):
    m = evaluate_events([prediction], reference([event(1)]))
    assert m["true_positives"] == 0


def test_empty_reference_does_not_invent_accuracy():
    m = evaluate_events([], reference([]))
    assert m["precision"] is None and m["recall"] is None and m["f1"] is None


def test_perfect_events():
    m = evaluate_events([event(1), event(6)], reference([event(1), event(6)]))
    assert m["f1"] == 1 and m["directional_bin_count_mae"] == 0


def test_unlabelled_location_allows_time_only_matching():
    m = evaluate_events([event(1)], reference([event(1, point=None)]))
    assert m["f1"] == 1


@pytest.mark.parametrize(
    "key,value", [("source_sha256", "bad"), ("config_sha256", "bad"), ("duration_seconds", 9)]
)
def test_reference_pair_rejects_mismatched_context(key, value):
    summary = {"source_sha256": "source", "config_sha256": "config", "duration_seconds": 10}
    summary[key] = value
    with pytest.raises(ValueError):
        validate_pair(summary, reference([]))


def test_predictions_outside_annotation_duration_rejected():
    with pytest.raises(ValueError):
        evaluate_events([event(12)], reference([]))
