"""Compact, scale-independent key-rotation interval model.

The daily inspection workload is generated from a smooth per-class curve in
the signal ``v``::

    y_c(v) = a_c + b_c * (v - 0.5) + epsilon

Each rotation class therefore needs only two calibrated numbers (level and
slope).  ``fit`` estimates them with ordinary least squares over sufficient
statistics -- one pass over the samples, no iteration, no randomness, and
order-independent sums -- and ``serialize`` stores them as fixed-point
integers.

The payload is ``6 + 4 * CLASSES`` bytes (46 bytes for the ten classes) and
does **not** grow with the number of records: quadrupling or doubling the
quarterly record volume leaves the table at exactly the same length, so the
96-byte budget keeps its margin instead of requiring periodic table cuts.

Because the fit averages every observation instead of memorizing per-bucket
residuals, night-time noise is averaged down rather than replayed at query
time: the serialized table cannot amplify jitter.
"""

from __future__ import annotations

import struct

_MAGIC = b"S19K"
_VERSION = 1
_CLASSES = 10

_HEADER_SIZE = 6          # magic(4) + version(1) + classes(1)
_PARAM_SIZE = 4           # uint16 intercept + int16 slope
PAYLOAD_SIZE = _HEADER_SIZE + _PARAM_SIZE * _CLASSES  # 46

_INTERCEPT_SCALE = 65535.0  # uint16 fixed point over the [0, 1] interval
_SLOPE_SCALE = 1000.0       # int16 fixed point; one code step is 0.001

# Strength of the fleet-wide common-slope prior, in centered sum-of-squares
# units (one observation contributes roughly Var(v-0.5) ~= 1/12).  The
# prior is deliberately mild: a class with one or two records is regularized
# toward the slope estimated from the whole daily fleet (the workload shares
# one signal response across classes), so a degenerate class cannot produce an
# explosive slope; a class with ~19 records keeps roughly 60% of its own OLS
# weight and one with ~140 records keeps over 97%, so well-observed classes
# stay essentially unbiased even if the class responses ever differ.
_SLOPE_PRIOR_STRENGTH = 0.25


def _unit(value):
    """Clamp a prediction/level into the legal [0, 1] range."""
    value = float(value)
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _pack_intercept(value):
    code = int(round(_unit(value) * _INTERCEPT_SCALE))
    return max(0, min(0xFFFF, code))


def _pack_slope(value):
    code = int(round(float(value) * _SLOPE_SCALE))
    return max(-0x8000, min(0x7FFF, code))


def fit(samples):
    """Fit one level/slope pair per rotation class from daily samples.

    Each sample is ``{"c": class_index, "v": signal_in_[0,1], "y": target}``.

    The per-class curves share one signal response in the workload, so the
    class slopes are regularized toward the within-class pooled slope.  This
    is a ridge estimate with a free class intercept: it stays the plain OLS
    fit for well-observed classes and cannot explode for a class that only
    has one or two records during a thin day.
    """
    if not samples:
        raise ValueError("samples are required")

    stats = [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(_CLASSES)]

    for item in samples:
        cls = int(item["c"])
        if not 0 <= cls < _CLASSES:
            raise ValueError("class index out of range")
        value = float(item["v"])
        if not 0.0 <= value <= 1.0:
            raise ValueError("value out of range")
        target = float(item["y"])

        u = value - 0.5
        row = stats[cls]
        row[0] += 1.0   # n
        row[1] += u     # sum u
        row[2] += target  # sum y
        row[3] += u * u  # sum u^2
        row[4] += u * target  # sum u*y

    # Within-class centered sufficient statistics.  Pooling them gives the
    # common-slope estimate that controls for each class's own level.
    fleet_n = 0.0
    fleet_y = 0.0
    pool_sxx = 0.0
    pool_sxy = 0.0
    centered = []
    for row in stats:
        n, su, sy, suu, suy = row
        if n <= 0:
            centered.append(None)
            continue
        fleet_n += n
        fleet_y += sy
        u_bar = su / n
        y_bar = sy / n
        sxx = suu - su * su / n
        sxy = suy - su * sy / n
        centered.append((n, u_bar, y_bar, sxx, sxy))
        if sxx > 1e-12:
            pool_sxx += sxx
            pool_sxy += sxy

    fleet_mean = fleet_y / fleet_n if fleet_n > 0 else 0.0
    pool_slope = pool_sxy / pool_sxx if pool_sxx > 1e-12 else 0.0

    params = []
    for info in centered:
        if info is None:
            # Class never observed: fleet-wide mean level, pooled response.
            params.append((fleet_mean, pool_slope))
            continue
        n, u_bar, y_bar, sxx, sxy = info
        # Ridge shrinkage of this class's slope toward the fleet slope.
        slope = ((sxy + _SLOPE_PRIOR_STRENGTH * pool_slope)
                 / (sxx + _SLOPE_PRIOR_STRENGTH))
        # Intercept is the class level consistent with the shrunk slope.
        intercept = y_bar - slope * u_bar
        params.append((intercept, slope))

    return {"classes": _CLASSES, "params": params}


def score(model, queries):
    """Predict the recommended interval score for each query.

    Each query is ``{"c": class_index, "v": signal_in_[0,1]}``.  Outputs are
    clamped to [0, 1] as required by the acceptance contract.
    """
    params = model["params"]
    predictions = []
    for query in queries:
        cls = int(query["c"])
        if not 0 <= cls < len(params):
            raise ValueError("class index out of range")
        value = float(query["v"])
        if not 0.0 <= value <= 1.0:
            raise ValueError("value out of range")

        intercept, slope = params[cls]
        prediction = float(intercept) + float(slope) * (value - 0.5)
        predictions.append(_unit(prediction))
    return predictions


def serialize(model):
    """Encode the compact model as a self-describing fixed-point payload."""
    classes = int(model["classes"])
    chunks = [_MAGIC, struct.pack("<BB", _VERSION, classes)]
    for intercept, slope in model["params"]:
        chunks.append(struct.pack("<Hh", _pack_intercept(intercept),
                                  _pack_slope(slope)))
    return b"".join(chunks)


def deserialize(data):
    """Decode a payload produced by :func:`serialize`."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < _HEADER_SIZE:
        raise ValueError("bad payload header")
    if bytes(data[:len(_MAGIC)]) != _MAGIC:
        raise ValueError("bad payload header")

    version, classes = struct.unpack_from("<BB", data, len(_MAGIC))
    if version != _VERSION or classes != _CLASSES:
        raise ValueError("bad payload shape")

    expected_length = _HEADER_SIZE + _PARAM_SIZE * classes
    if len(data) != expected_length:
        raise ValueError("bad payload length")

    params = []
    offset = _HEADER_SIZE
    for _ in range(classes):
        intercept_code, slope_code = struct.unpack_from("<Hh", data, offset)
        offset += _PARAM_SIZE
        params.append((intercept_code / _INTERCEPT_SCALE,
                       slope_code / _SLOPE_SCALE))
    return {"classes": classes, "params": params}
