"""Float64 regression diagnostics with an exact fallback for extreme scales."""

from itertools import repeat
from math import inf, isqrt, ldexp, sqrt

import numpy as np
from sklearn.metrics import r2_score


def _ordinary_scale(values):
    # This leaves headroom for centering, squaring, weighting and reduction.
    # It also bounds the dynamic range lost in the CV path's common scaling.
    magnitude = np.abs(values)
    return bool(
        np.all(magnitude <= 2.0**120)
        and not np.any((magnitude != 0) & (magnitude < 2.0**-120))
    )


def public_r2(target, prediction, sample_weight):
    """Keep sklearn's public validation and ordinary floating-point result."""
    if (
        len(target) < 2
        or not isinstance(prediction, np.ndarray)
        or prediction.shape != target.shape
        or prediction.dtype.kind not in "iuf"
        or prediction.dtype.itemsize > 8
    ):
        return r2_score(target, prediction, sample_weight=sample_weight)

    weights = None if sample_weight is None else np.asarray(sample_weight)
    if weights is not None and (
        weights.shape != target.shape
        or weights.dtype.kind not in "biuf"
        or weights.dtype.itemsize > 8
    ):
        return r2_score(target, prediction, sample_weight=sample_weight)
    values = (target, prediction) if weights is None else (target, prediction, weights)
    if all(map(_ordinary_scale, values)):
        if weights is not None and (np.any(weights < 0) or not np.any(weights > 0)):
            return r2_score(target, prediction, sample_weight=sample_weight)
        positive = True if weights is None else weights > 0
        low = np.min(target, where=positive, initial=np.inf)
        high = np.max(target, where=positive, initial=-np.inf)
        if low == high:
            return float(np.all(target == prediction, where=positive))
        if not _centering_at_risk(low, high, len(target), weights, positive):
            return r2_score(target, prediction, sample_weight=sample_weight)
    elif not all(np.isfinite(value).all() for value in values) or (
        weights is not None and (np.any(weights < 0) or not np.any(weights > 0))
    ):
        return r2_score(target, prediction, sample_weight=sample_weight)
    return _exact_metric(target, prediction, weights, "r2")


def _centering_at_risk(low, high, size, weights, positive):
    """Check a conservative upper bound on the relative centering term."""
    # For sequential binary64 reductions (or better), 4*n*u times the largest
    # absolute target bounds the rounding error of the weighted mean.
    if size >= 2**49:
        return True
    mean_uncertainty = size * 2.0**-51 * max(abs(low), abs(high))
    weight_ratio = 1.0
    if weights is not None:
        effective = np.asarray(weights, dtype=np.float64)
        smallest = np.min(effective, where=positive, initial=np.inf)
        weight_ratio = float(effective.max() / smallest)
    # The least variance consistent with the endpoints is at least span**2
    # divided by 2*n*weight_ratio. The factor 2 outside the root leaves slack
    # for the rounded bound. 2**-36 budgets the variance inflation alone.
    required_span = 2.0 * mean_uncertainty * sqrt(size * weight_ratio / 2.0**-36)
    return high - low <= required_span


def cv_regression_score(target, prediction, weight, metric):
    """Return one CV fold score in original units with its diagnostic name."""
    name = {
        "r2": "r2",
        "mae": "mae_original_units",
    }.get(metric, "rmse_original_units")
    metric = "rmse" if metric == "loss" else metric
    values = (target, prediction) if weight is None else (target, prediction, weight)
    if all(map(_ordinary_scale, values)):
        # Subtract before reducing. Dividing the operands first can round a real
        # residual to zero. The ordinary-scale bound keeps the weighted sum safe.
        residual = np.subtract(target, prediction, dtype=np.float64)
        if metric == "mae":
            np.abs(residual, out=residual)
            score = np.average(residual, weights=weight)
        else:
            np.square(residual, out=residual)
            squared = float(np.average(residual, weights=weight))
            if metric == "rmse":
                score = np.sqrt(squared)
            else:
                center = np.average(target, weights=weight)
                deviation = np.subtract(target, center, dtype=np.float64)
                # Recenter in residual coordinates so the rounded target mean
                # does not consume half the variance of adjacent floats.
                deviation -= np.average(deviation, weights=weight)
                np.square(deviation, out=deviation)
                variance = float(np.average(deviation, weights=weight))
                score = _r2(squared, variance)
    else:
        score = _exact_metric(target, prediction, weight, metric)
    if not np.isfinite(score):
        raise ValueError("CV metric cannot be represented as finite float64.")
    return name, float(score)


def cv_score_statistics(scores):
    """Return fold mean and sample SD, preserving the ordinary reduction."""
    if _ordinary_scale(scores):
        return float(scores.mean()), float(scores.std(ddof=1))
    from fractions import Fraction

    values = [Fraction(float(value)) for value in scores]
    count = len(values)
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / (count - 1)
    return float(mean), _rounded_sqrt(variance)


def _r2(residual, variance):
    if variance == 0:
        return 1.0 if residual == 0 else 0.0
    return 1 - residual / variance


def _exact_metric(target, prediction, weight, metric):
    from fractions import Fraction

    mass = error = center = second = 0
    weights = repeat(1, len(target)) if weight is None else weight
    for target_value, prediction_value, weight_value in zip(
        target, prediction, weights, strict=True
    ):
        if weight_value == 0:
            continue
        w = Fraction(float(weight_value))
        y = Fraction(float(target_value))
        residual = y - Fraction(float(prediction_value))
        mass += w
        error += w * (abs(residual) if metric == "mae" else residual**2)
        if metric == "r2":
            center += w * y
            second += w * y**2
    if metric == "r2":
        result = _r2(error, second - center**2 / mass)
    elif metric == "rmse":
        return _rounded_sqrt(error / mass)
    else:
        result = error / mass
    try:
        return float(result)
    except OverflowError:
        return inf if result > 0 else -inf


def _rounded_sqrt(value):
    """Round the square root of an exact nonnegative ratio to binary64."""
    numerator, denominator = value.as_integer_ratio()
    if not numerator:
        return 0.0
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        below = numerator < denominator << exponent
    else:
        below = numerator << -exponent < denominator
    exponent -= below
    step = max(exponent // 2 - 52, -1074)
    if step >= 0:
        denominator <<= 2 * step
    else:
        numerator <<= -2 * step
    mantissa = isqrt(numerator // denominator)
    midpoint = denominator * (2 * mantissa + 1) ** 2
    if 4 * numerator > midpoint or (4 * numerator == midpoint and mantissa % 2):
        mantissa += 1
    try:
        return ldexp(float(mantissa), step)
    except OverflowError:
        return inf
