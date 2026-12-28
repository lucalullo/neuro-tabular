"""Numerical normalization using bounded tiles over borrowed numeric columns."""

import numpy as np
import pandas as pd

MAX_CELLS = 1 << 18


def layout(rows, width, max_cells=MAX_CELLS):
    row_step = min(rows, max_cells)
    return row_step, min(width, max(1, max_cells // row_step))


def blocks(length, step):
    return (slice(first, min(first + step, length)) for first in range(0, length, step))


def native_columns(frame, names, max_cells=MAX_CELLS):
    # Per-column access is equivalent to native table selection only for a
    # standard frame. Leave subclass dispatch and propagation of attrs native.
    if (
        type(frame) is not pd.DataFrame
        or frame.attrs
        or not len(frame)
        or len(frame) * len(names) <= max_cells
        or not all(isinstance(name, str) for name in names)
        # Non-default NumPy policies must retain native error ordering.
        or np.geterr()
        != dict(divide="warn", over="warn", under="ignore", invalid="warn")
    ):
        return None
    vectors = []
    for name in names:
        column = frame[name]
        dtype = column.dtype
        if (
            not isinstance(dtype, np.dtype)
            or dtype.kind not in "iuf"
            or dtype.itemsize > 8
        ):
            return None
        vector = column.to_numpy(copy=False)
        if vector.ndim != 1 or len(vector) != len(frame):
            return None
        vectors.append(vector)
    return tuple(vectors)


def scan_infinite(vectors, names, scratch):
    """Preserve the complete list and precedence of raw infinite-value errors."""
    bad = []
    for name, vector in zip(names, vectors, strict=True):
        if vector.dtype.kind != "f":
            continue
        for rows in blocks(len(vector), len(scratch)):
            part = vector[rows]
            flags = scratch[: len(part)]
            np.isinf(part, out=flags)
            if flags.any():
                bad.append(name)
                break
    if bad:
        raise ValueError(f"Numerical columns contain infinite values: {bad!r}.")


def contiguous_rows(vectors):
    """Borrow a contiguous matrix only when the column buffers prove its layout."""
    first = vectors[0]
    root = first.base
    rows, width = len(first), len(vectors)
    if type(root) is not np.ndarray or not root.flags.c_contiguous:
        return None
    dtype = np.dtype(np.float64)
    itemsize = dtype.itemsize
    stride = width * itemsize
    address = first.__array_interface__["data"][0]
    offset = address - root.__array_interface__["data"][0]
    if offset < 0 or offset + rows * stride > root.nbytes:
        return None
    if not all(
        v.base is root
        and v.dtype == dtype
        and v.strides == (stride,)
        and v.__array_interface__["data"][0] == address + column * itemsize
        for column, v in enumerate(vectors)
    ):
        return None
    view = np.ndarray((rows, width), dtype=dtype, buffer=root, offset=offset)
    view.flags.writeable = False
    return view


def row_tiles_allowed(pp, vectors, max_cells):
    return (
        len(vectors) <= max_cells
        and not getattr(pp, "_numeric_extreme_", {})
        and np.geterr()
        == dict(divide="warn", over="warn", under="ignore", invalid="warn")
        and all(
            np.isfinite(s).all()
            for s in (pp.numeric_medians_, pp.numeric_centers_, pp.numeric_scales_)
        )
        and (pp.numeric_scales_ > 0).all()
        and (
            pp.numeric_strategy != "robust"
            or (np.isfinite(pp.smooth_clip_limit) and pp.smooth_clip_limit > 0)
        )
    )


def transform_rows(pp, source, max_cells):
    """Validate and normalize bounded, C-contiguous tiles in row order."""
    rows, width = source.shape
    step = min(rows, max_cells // width)
    work = np.empty((step, width), dtype=np.float64)
    flags = np.empty(work.shape, dtype=np.bool_)
    result = np.empty((rows, 2 * width), dtype=np.float32)
    infinite = np.zeros(width, dtype=np.bool_)
    limit = float(np.finfo(np.float32).max)
    finite = representable = True
    for index in blocks(rows, step):
        height = index.stop - index.start
        values, mask = work[:height], flags[:height]
        np.copyto(values, source[index])
        np.isinf(values, out=mask)
        raw_infinite = mask.any(axis=0)
        infinite |= raw_infinite
        if raw_infinite.any():
            continue
        np.isnan(values, out=mask)
        result[index, width:] = mask
        np.copyto(values, pp.numeric_medians_, where=mask)
        with np.errstate(over="ignore", invalid="ignore"):
            np.subtract(values, pp.numeric_centers_, out=values)
            np.divide(values, pp.numeric_scales_, out=values)
            if pp.numeric_strategy == "robust":
                np.divide(values, pp.smooth_clip_limit, out=values)
                np.tanh(values, out=values)
                np.multiply(values, pp.smooth_clip_limit, out=values)
        minimum, maximum = values.min(), values.max()
        if not (np.isfinite(minimum) and np.isfinite(maximum)):
            finite = False
        elif minimum < -limit or maximum > limit:
            representable = False
        else:
            np.copyto(result[index, :width], values, casting="unsafe")
    if infinite.any():
        bad = [
            name
            for name, flag in zip(pp.numeric_features_, infinite, strict=True)
            if flag
        ]
        raise ValueError(f"Numerical columns contain infinite values: {bad!r}.")
    if not finite:
        raise ValueError("Numerical preprocessing produced non-finite values.")
    if not representable:
        raise ValueError(
            "Numerical preprocessing cannot be represented safely in float32."
        )
    return result


def transform(pp, vectors, *, max_cells=MAX_CELLS):
    if row_tiles_allowed(pp, vectors, max_cells):
        contiguous = contiguous_rows(vectors)
        if contiguous is not None:
            return transform_rows(pp, contiguous, max_cells)
    n, width = len(vectors[0]), len(vectors)
    row_step, col_step = layout(n, width, max_cells)
    # A Fortran workspace matches the usual pandas numeric-column access order.
    working = np.empty((row_step, col_step), dtype=np.float64, order="F")
    flags = np.empty(working.shape, dtype=bool, order="F")
    scan_infinite(vectors, pp.numeric_features_, flags[:, 0])

    result = np.empty((n, 2 * width), dtype=np.float32)
    extremes = getattr(pp, "_numeric_extreme_", {})
    finite, representable = True, True
    float_limit = float(np.finfo(np.float32).max)

    for cols in blocks(width, col_step):
        extremes_here = [
            (index - cols.start, parameters)
            for index, parameters in extremes.items()
            if cols.start <= index < cols.stop
        ]
        for rows in blocks(n, row_step):
            count = rows.stop - rows.start
            size = cols.stop - cols.start
            values = working[:count, :size]
            missing = flags[:count, :size]
            for j, vector in enumerate(vectors[cols]):
                np.copyto(values[:, j], vector[rows], casting="unsafe")
            np.isnan(values, out=missing)
            result[rows, width + cols.start : width + cols.stop] = missing
            for column, (exponent, anchor, median, center, spread) in extremes_here:
                normalized = np.ldexp(values[:, column], -exponent) - anchor
                np.copyto(normalized, median, where=missing[:, column])
                with np.errstate(over="ignore"):
                    values[:, column] = (normalized - center) / spread
                missing[:, column] = False

            np.copyto(values, pp.numeric_medians_[cols], where=missing)
            with np.errstate(over="ignore", invalid="ignore"):
                np.subtract(values, pp.numeric_centers_[cols], out=values)
                np.divide(values, pp.numeric_scales_[cols], out=values)
                if pp.numeric_strategy == "robust":
                    limit = pp.smooth_clip_limit
                    np.divide(values, limit, out=values)
                    np.tanh(values, out=values)
                    np.multiply(values, limit, out=values)
            minimum, maximum = values.min(), values.max()
            if not (np.isfinite(minimum) and np.isfinite(maximum)):
                finite = False
            elif minimum < -float_limit or maximum > float_limit:
                representable = False
            else:
                np.copyto(result[rows, cols], values, casting="unsafe")
    if not finite:
        raise ValueError("Numerical preprocessing produced non-finite values.")
    if not representable:
        raise ValueError(
            "Numerical preprocessing cannot be represented safely in float32."
        )
    return result
