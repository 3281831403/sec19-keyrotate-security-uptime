"""Public acceptance tests for sec19-keyrotate-security-uptime."""

from __future__ import annotations

import random

from keyrotate import deserialize, fit, score, serialize

QUALITY_MIN = 0.82
SIZE_MAX = 96

CLASSES = 10
BASE = (0.62, 0.55, 0.71, 0.48, 0.58, 0.66, 0.52, 0.75, 0.44, 0.60)
SLOPE = 0.5
SCALE = 0.35


def _event(rng, classes, slope, noise, shift):
    cls = rng.randrange(classes)
    value = rng.random()
    target = BASE[cls] + shift + slope * (value - 0.5) + rng.gauss(0.0, noise)
    return cls, value, min(1.0, max(0.0, target))


def make_workload(seed, count=260, probes=200, noise=0.025, classes=10, slope=0.5,
                  shift=0.0, shuffle=False):
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        cls, value, target = _event(rng, classes, slope, noise, shift)
        samples.append({"c": cls, "v": value, "y": target})
    queries = []
    truth = []
    for _ in range(probes):
        cls, value, target = _event(rng, classes, slope, noise, shift)
        queries.append({"c": cls, "v": value})
        truth.append(target)
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    total = 0.0
    for pred, actual in zip(preds, truth):
        error = abs(float(pred) - float(actual))
        total += min(1.0, error / SCALE)
    return max(0.0, 1.0 - total / len(truth))


def check_output(preds, queries):
    assert len(preds) == len(queries)
    for pred in preds:
        assert 0.0 <= float(pred) <= 1.0


def measure(seed, **options):
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload, restored, workload


def assert_balanced(seed, **options):
    quality, size, _, _, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


def test_small_scale_correctness():
    assert_balanced(seed=141, count=260, probes=200)


def test_repeatable_output():
    first = measure(seed=242, count=280, probes=180)
    second = measure(seed=242, count=280, probes=180)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(seed=242, count=280, probes=180)


def test_boundary_sample_count():
    assert_balanced(seed=343, count=190, probes=160)


def test_tradeoff_under_load():
    assert_balanced(seed=444, count=620, probes=300)


def test_roundtrip_preserves_scores():
    workload = make_workload(seed=545, count=320, probes=200)
    model = fit(workload["samples"])
    payload = serialize(model)
    first = score(deserialize(payload), workload["queries"])
    second = score(deserialize(payload), workload["queries"])
    assert first == second
    check_output(first, workload["queries"])
    quality = quality_of(first, workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(payload) <= SIZE_MAX
