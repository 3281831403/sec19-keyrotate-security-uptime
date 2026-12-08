"""Per-class interval curve with calibration cells."""

from __future__ import annotations

import struct

_MAGIC = b"S19W"
_CLASSES = 10
_MIN_CELLS = 6
_MAX_CELLS = 256
_SLOPE_STEP = 50.0


def _bucket(value, cells):
    index = int(float(value) * cells)
    if index < 0:
        return 0
    if index >= cells:
        return cells - 1
    return index


def _unit(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _byte(value):
    return int(round(_unit(value) * 255.0))


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    cells = len(samples) // 12
    if cells < _MIN_CELLS:
        cells = _MIN_CELLS
    if cells > _MAX_CELLS:
        cells = _MAX_CELLS
    stats = [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(_CLASSES)]
    parsed = []
    total = 0.0
    count = 0
    for item in samples:
        cls = int(item["c"])
        if not 0 <= cls < _CLASSES:
            raise ValueError("class index out of range")
        value = float(item["v"])
        if not 0.0 <= value <= 1.0:
            raise ValueError("value out of range")
        target = float(item["y"])
        u = value - 0.5
        cell = stats[cls]
        cell[0] += 1.0
        cell[1] += u
        cell[2] += target
        cell[3] += u * u
        cell[4] += u * target
        parsed.append((cls, value, target))
        total += target
        count += 1
    global_mean = total / count
    params = []
    for cls in range(_CLASSES):
        n, su, sy, suu, suy = stats[cls]
        if n >= 2.0:
            denom = n * suu - su * su
            slope = 0.0 if abs(denom) < 1e-9 else (n * suy - su * sy) / denom
            intercept = (sy - slope * su) / n
        else:
            slope = 0.0
            intercept = global_mean
        slope = max(-1.2, min(1.2, slope))
        params.append((_byte(intercept), int(round(slope * _SLOPE_STEP))))
    sums = [[0.0] * cells for _ in range(_CLASSES)]
    seen = [[0] * cells for _ in range(_CLASSES)]
    for cls, value, target in parsed:
        intercept, slope = params[cls]
        base = intercept / 255.0 + (slope / _SLOPE_STEP) * (value - 0.5)
        bucket = _bucket(value, cells)
        sums[cls][bucket] += target - base
        seen[cls][bucket] += 1
    table = []
    for cls in range(_CLASSES):
        row = []
        for bucket in range(cells):
            if seen[cls][bucket]:
                residual = sums[cls][bucket] / seen[cls][bucket]
                residual = max(-0.5, min(0.5, residual))
                row.append(max(0, min(255, 128 + int(round(residual * 255.0)))))
            else:
                row.append(128)
        table.append(row)
    return {"params": params, "table": table, "cells": cells}


def score(model, queries):
    params = model["params"]
    table = model["table"]
    cells = model["cells"]
    out = []
    for query in queries:
        cls = int(query["c"])
        value = float(query["v"])
        if not 0 <= cls < _CLASSES:
            raise ValueError("class index out of range")
        intercept, slope = params[cls]
        prediction = intercept / 255.0 + (slope / _SLOPE_STEP) * (value - 0.5)
        prediction += (table[cls][_bucket(value, cells)] - 128) / 255.0
        out.append(_unit(prediction))
    return out


def serialize(model):
    chunks = [_MAGIC, struct.pack("<BH", _CLASSES, model["cells"])]
    for intercept, slope in model["params"]:
        chunks.append(struct.pack("<Bb", intercept, slope))
    for row in model["table"]:
        chunks.append(bytes(row))
    return b"".join(chunks)


def deserialize(data):
    if len(data) < 7 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    classes, cells = struct.unpack("<BH", data[4:7])
    if classes != _CLASSES or cells < _MIN_CELLS:
        raise ValueError("bad payload shape")
    if len(data) != 7 + 2 * classes + classes * cells:
        raise ValueError("bad payload length")
    params = []
    offset = 7
    for _ in range(classes):
        intercept, slope = struct.unpack("<Bb", data[offset:offset + 2])
        offset += 2
        params.append((intercept, slope))
    table = []
    for _ in range(classes):
        table.append(list(data[offset:offset + cells]))
        offset += cells
    return {"params": params, "table": table, "cells": cells}
