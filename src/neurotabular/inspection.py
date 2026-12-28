"""Opt-in effects on validation inputs. Never imported by the ordinary estimators."""

from __future__ import annotations

from copy import copy
from numbers import Integral

import numpy as np
import pandas as pd
import torch

from ._regression_metrics import cv_regression_score

__all__ = ["explain", "permutation_importance"]


def _columns(model, X):
    if not hasattr(model, "_model_") or not hasattr(model, "_preprocessor_"):
        raise ValueError("A fitted NeuroTabular estimator is required.")
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("Provide a nonempty DataFrame with unique feature names.")
    names = pd.Index(model._preprocessor_.feature_names_, tupleize_cols=False)
    if len(names) != X.shape[1] or -1 in X.columns.get_indexer(names):
        raise ValueError("Columns differ from the fitted schema.")
    return names


def _count(v, minimum):
    if isinstance(v, bool) or not isinstance(v, Integral) or v < minimum:
        raise ValueError(f"Expected an integer of at least {minimum}.")
    return int(v)


def _inputs(model):
    """Use a separate diagnostics namespace. Parameters and transform state are read-only."""
    proxy = copy(model)
    proxy._preprocessor_ = copy(model._preprocessor_)
    return proxy


def _performance(model, y):
    if hasattr(model, "classes_"):
        labels = pd.Index(model.classes_)
        rows = np.arange(len(y))
        index = labels.get_indexer(y)
        if (index < 0).any():
            raise ValueError("Validation labels must come from classes_.")

        def log_score(x):
            p = model.predict_proba(x)[rows, index]
            if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                raise ArithmeticError("Invalid prediction.")
            return np.log(p.clip(min=np.finfo(np.float64).eps)).mean()

        return log_score, "log_loss"
    target = np.asarray(y, dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError("Expected finite targets.")

    def negative_mae(x):
        prediction = model.predict(x)
        try:
            return -cv_regression_score(target, prediction, None, "mae")[1]
        except ValueError as exc:
            raise ArithmeticError("Unrepresentable MAE.") from exc

    return negative_mae, "mae"


def permutation_importance(model, X, y, *, repeats=5, random_state=0, groups=None):
    """Increase in validation loss after shuffling a raw feature or a group.

    Supply exchangeable, unseen validation rows. y follows the positional order of X.
    Classification uses log loss and regression uses MAE. Retain negative changes.
    Groups map a name to disjoint lists of columns. Omitted columns remain fixed.
    """
    names = _columns(model, X)
    if isinstance(y, pd.Series) and not y.index.equals(X.index):
        raise ValueError("Mismatched validation index.")
    target = np.asarray(y)
    if target.shape != (len(X),) or len(X) < 2 or pd.isna(target).any():
        raise ValueError("Supply one observed target for each of at least two rows.")
    repeats = _count(repeats, 2)
    if groups is None:
        groups = {name: [name] for name in names}
    if not hasattr(groups, "items"):
        raise TypeError("Pass a mapping from group names to columns.")
    jobs = {}
    seen = set()
    for key, columns in groups.items():
        if isinstance(columns, (str, bytes)):
            raise TypeError("Pass a list of columns.")
        cols = tuple(columns)
        if (
            not cols
            or len(set(cols)) != len(cols)
            or any(c in seen or c not in names for c in cols)
        ):
            raise ValueError(
                "Groups must contain distinct, known and non-overlapping features."
            )
        jobs[key] = cols
        seen.update(cols)
    if not jobs:
        raise ValueError("No groups.")
    rng = np.random.default_rng(_count(random_state, 0))
    score, metric = _performance(_inputs(model), target)
    reference = score(X)
    drops = np.empty((len(jobs), repeats))
    for j in range(repeats):
        order = rng.permutation(len(X))
        for i, columns in enumerate(jobs.values()):
            changed = X.copy(deep=False)
            for column in columns:
                changed[column] = X[column].array.take(order)
            drops[i, j] = reference - score(changed)
            del changed
    if not np.isfinite(drops).all():
        raise ArithmeticError("Unrepresentable loss change.")
    table = pd.DataFrame(drops, index=pd.Index(list(jobs), tupleize_cols=False))
    table.columns = [f"repeat_{i}" for i in range(repeats)]
    with np.errstate(over="raise", invalid="raise"):
        table.insert(0, "std", drops.std(axis=1, ddof=1))
        table.insert(0, "importance", drops.mean(axis=1))
    table.attrs.update(metric=metric, baseline_loss=float(-reference))
    return table.sort_values("importance", ascending=False, kind="stable")


def _coordinates(pre, net, data, device):
    numeric = torch.as_tensor(data.numerical, device=device)
    categorical = torch.as_tensor(data.categorical, device=device)
    nums, cats = list(pre.numeric_features_), list(pre.categorical_features_)
    freq = pre.n_frequency_features_
    encoded = net.numerical_embedding(numeric)
    size = encoded.shape[1] - freq
    if size != 0 and (not nums or size % len(nums)):
        raise ValueError("Unknown numerical layout.")
    if net.numerical_embedding.mode == "scalar":
        owners = nums * 2
    else:
        owners = [name for name in nums for _ in range(size // max(1, len(nums)))]
    if freq:
        owners.extend(cats)
    pieces = [encoded] if encoded.shape[1] else []
    for j, layer in enumerate(net.embeddings):
        part = layer(categorical[:, j])
        pieces.append(part)
        owners.extend([cats[j]] * part.shape[1])
    matrix = torch.cat(pieces, dim=1) if len(pieces) > 1 else pieces[0]
    if len(owners) != matrix.shape[1]:
        raise ValueError("Unknown feature layout.")
    return matrix, owners


def _component(model, label):
    if not hasattr(model, "classes_"):
        if label is not None:
            raise ValueError("No class for regression.")
        return None
    labels = pd.Index(model.classes_)
    if label is None:
        if len(labels) != 2:
            raise ValueError("Specify a single class label for multiclass.")
        return 1
    if not pd.api.types.is_scalar(label) or pd.isna(label) or label not in labels:
        raise ValueError("Unknown class.")
    return int(labels.get_loc(label))


def _response(model, coords, component):
    net = model._model_
    logits = net.output(net.backbone(net.input_projection(coords))).squeeze(1)
    if component is None:
        if model.target_is_constant_:
            return logits.double() * 0 + model.target_mean_
        return (
            logits.double() * model._target_spread_ + model._target_center_
        ) * model._target_magnitude_
    proba = model._task_.transform(logits)
    if proba.ndim == 1:
        return proba.double() if component == 1 else 1 - proba.double()
    p = proba.double()
    return p[:, component] / p.sum(dim=1)


def _integrate(model, X, *, baseline, label=None, steps=32):
    """Integrated gradients on the learned representation relative to one reference row.

    Local effects sum approximately to the change in probability for the fixed
    label or in predicted target units. Check residual and grid_drift before use.
    Does not interpolate category IDs. Uses bounded path batches.
    """
    names = _columns(model, X)
    _columns(model, baseline)
    if len(baseline) != 1:
        raise ValueError("Supply one reference row.")
    steps = _count(steps, 4)
    if steps % 2:
        raise ValueError("Choose an even number of intervals.")
    idx = _component(model, label)
    net = model._model_
    if any(m.training for m in net.modules()) or torch.is_inference_mode_enabled():
        raise RuntimeError("Use the fitted model in eval mode outside inference_mode.")
    state = copy(model._preprocessor_)
    device = torch.device(model.device_)
    limit = min(256, model.inference_batch_size_)
    if limit < 1:
        raise ValueError("Empty batch.")
    rows = []
    with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        with torch.no_grad():
            ref, fields = _coordinates(state, net, state.transform(baseline), device)
            origin = _response(model, ref, idx).item()
        index = names.get_indexer(fields)
        if min(index) < 0 or len(set(index)) != len(names):
            raise ValueError("Feature map incomplete.")
        owners = torch.as_tensor(index, device=device)

        def collect(integral, panels, delta):
            dest = integral.new_zeros((len(delta), len(names)))
            return dest.index_add_(1, owners, integral.mul(delta).div_(panels))

        for start in range(0, len(X), limit):
            with torch.no_grad():
                point, _ = _coordinates(
                    state, net, state.transform(X.iloc[start : start + limit]), device
                )
                change = point - ref
                values = _response(model, point, idx).double()
                fine = torch.zeros_like(point, dtype=torch.float64)
                coarse = torch.zeros_like(fine)
            for j in range(steps + 1):
                node = (ref + change * (j / steps)).requires_grad_(True)
                (gradient,) = torch.autograd.grad(
                    _response(model, node, idx).sum(), node
                )
                weight = 0.5 if j in (0, steps) else 1.0
                fine.add_(gradient, alpha=weight)
                if j % 2 == 0:
                    coarse.add_(gradient, alpha=weight)
            exact = collect(fine, steps, change)
            diff = (exact - collect(coarse, steps // 2, change)).abs().sum(dim=1)
            rows.append(
                torch.cat((exact, values[:, None], diff[:, None]), dim=1).cpu().numpy()
            )
    raw = np.concatenate(rows) if len(rows) > 1 else rows[0]
    if not np.isfinite(raw).all() or not np.isfinite(origin):
        raise ArithmeticError("Non-finite explanation.")
    contributions = pd.DataFrame(raw[:, :-2], columns=names, index=X.index)
    response = pd.Series(raw[:, -2], index=X.index)
    gap = response - origin - contributions.sum(axis=1)
    return {
        "contributions": contributions,
        "baseline": origin,
        "prediction": response,
        "residual": gap,
        "grid_drift": pd.Series(raw[:, -1], index=X.index),
        "label": None if idx is None else model.classes_[idx],
    }


def explain(model, X, *, baseline, label=None):
    """Report a local effect only after two successive accuracy checks.

    The response is the probability of label or the original regression value.
    To avoid changing the result of a row as a function of its neighbours,
    the first accepted grid is recorded separately for each position.
    Use a single baseline DataFrame row. Binary defaults to classes_[1].
    For multiclass choose a label explicitly. Regression uses target units.
    Raises ArithmeticError if any row fails to converge by 2048 intervals.
    """
    _columns(model, X)
    _columns(model, baseline)
    if len(baseline) != 1:
        raise ValueError("Supply one reference row.")
    scale = 1.0 if hasattr(model, "classes_") else float(model.target_scale_)
    if not np.isfinite(scale) or scale <= 0:
        raise ArithmeticError("Invalid target scale.")
    scale = max(1.0, scale)
    todo = np.arange(len(X))
    active = np.zeros(len(X), dtype=bool)
    result = np.empty((len(X), X.shape[1] + 4), dtype=np.float64)
    for count in (128, 256, 512, 1024, 2048):
        explanation = _integrate(
            model, X.iloc[todo], baseline=baseline, label=label, steps=count
        )
        if count == 128:
            origin = explanation["baseline"]
            task_label = explanation["label"]
            names = explanation["contributions"].columns
        if origin != explanation["baseline"] or task_label != explanation["label"]:
            raise ArithmeticError("Reference changed during integration.")
        residual = explanation["residual"].to_numpy()
        drift = explanation["grid_drift"].to_numpy()
        accepted = (np.abs(residual) <= 0.005 * scale) & (drift <= 0.02 * scale)
        chosen = active[todo] & accepted
        idx = todo[chosen]
        result[idx, :-4] = explanation["contributions"].to_numpy()[chosen]
        result[idx, -4] = explanation["prediction"].to_numpy()[chosen]
        result[idx, -3] = residual[chosen]
        result[idx, -2] = drift[chosen]
        result[idx, -1] = count
        active[todo] = accepted
        todo = todo[~chosen]
        if len(todo) == 0:
            break
    if len(todo):
        raise ArithmeticError(f"Unstable attribution at row positions {todo.tolist()}")
    if not np.isfinite(result).all():
        raise ArithmeticError("Non-finite explanation.")

    def vector(i):
        return pd.Series(result[:, i], index=X.index)

    return {
        "contributions": pd.DataFrame(result[:, :-4], columns=names, index=X.index),
        "baseline": origin,
        "prediction": vector(-4),
        "residual": vector(-3),
        "grid_drift": vector(-2),
        "intervals": vector(-1).astype("int64"),
        "label": task_label,
    }
