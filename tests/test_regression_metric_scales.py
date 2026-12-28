"""Regression arithmetic and API routing with no learned model."""

import math
import unittest
from fractions import Fraction

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError, UndefinedMetricWarning
from sklearn.metrics import r2_score

from neurotabular import NeuroTabularRegressor
from neurotabular._regression_metrics import (
    _rounded_sqrt,
    cv_regression_score,
    cv_score_statistics,
    public_r2,
)


class FixedRegressor(NeuroTabularRegressor):
    """Supply predetermined fixture values without model construction or dispatch."""

    def predict(self, X):
        return self.fixture_prediction


class RegressionMetricTests(unittest.TestCase):
    def test_public_score_routes_to_stable_r2(self):
        estimator = FixedRegressor()
        X = pd.DataFrame({"x": [0.0, 1.0]})
        with self.assertRaises(NotFittedError):
            estimator.score(X, [-1e200, 1e200])
        estimator._model_ = object()
        estimator._preprocessor_ = object()
        for scale in (1e-200, 1.0, 1e200):
            with self.subTest(scale=scale), np.errstate(all="raise"):
                estimator.fixture_prediction = np.array([-0.5 * scale, 0.5 * scale])
                self.assertEqual(estimator.score(X, [-scale, scale]), 0.75)

    def test_public_r2_preserves_sklearn_weight_validation(self):
        target = np.array([3.0, 1.0, 9.0, 7.0])
        pred = np.array([3.0, 1.5, 6.0, 3.0])
        for weight in (None, [1.0, 2.0, 0.0, 4.0]):
            self.assertEqual(
                public_r2(target, pred, weight),
                r2_score(target, pred, sample_weight=weight),
            )
        column_weight = [[1.0], [2.0], [0.0], [4.0]]
        try:
            expected = r2_score(target, pred, sample_weight=column_weight)
        except ValueError:
            with self.assertRaises(ValueError):
                public_r2(target, pred, column_weight)
        else:
            self.assertEqual(public_r2(target, pred, column_weight), expected)
        with self.assertRaises(ValueError):
            public_r2(target, pred, [1.0, 2.0])
        nonfinite_weight = [1.0, np.nan, 2.0, 3.0]
        try:
            expected = r2_score(target, pred, sample_weight=nonfinite_weight)
        except ValueError:
            with self.assertRaises(ValueError):
                public_r2(target, pred, nonfinite_weight)
        else:
            actual = public_r2(target, pred, nonfinite_weight)
            if math.isnan(expected):
                self.assertTrue(math.isnan(actual))
            else:
                self.assertEqual(actual, expected)
        with self.assertWarns(UndefinedMetricWarning):
            self.assertTrue(math.isnan(public_r2(target[:1], pred[:1], None)))

    def test_public_r2_extreme_weights_and_zero_effective_rows(self):
        weight = np.array([1e300, 1e300, 0.0])
        target = np.array([-1e200, 1e200, -1.7e308])
        pred = np.array([-0.5e200, 0.5e200, 1.7e308])
        with np.errstate(all="raise"):
            self.assertEqual(public_r2(target, pred, weight), 0.75)
            self.assertEqual(public_r2(np.full(2, 1e200), np.full(2, 1e200), None), 1.0)
            self.assertEqual(public_r2(np.full(2, 1e200), np.full(2, 1e199), None), 0.0)

    def test_boolean_sample_weights_are_supported_on_extreme_scale(self):
        target = np.array([-1e200, 1e200, -1.7e308])
        pred = np.array([-0.5e200, 0.5e200, 1.7e308])
        with np.errstate(all="raise"):
            self.assertEqual(
                public_r2(target, pred, np.array([True, True, False])), 0.75
            )

    def test_cv_residual_and_variance_at_different_scales(self):
        y = np.array([-1e-170, 1e-170, 0.0])
        p = np.array([-0.5e-170, 0.5e-170, 1.0])
        w = np.array([1.0, 1.0, 1e-36])
        with np.errstate(all="raise"):
            name, value = cv_regression_score(y, p, w, "r2")
            self.assertEqual(name, "r2")
            self.assertTrue(math.isclose(value, -5e303, rel_tol=3e-16))
            y = np.array([1.0e200, 0.0, 0.0])
            p = np.array([1.0e200, 1.0, -1.0])
            for metric in ("loss", "rmse"):
                self.assertEqual(
                    cv_regression_score(y, p, None, metric),
                    ("rmse_original_units", math.sqrt(2 / 3)),
                )
            self.assertEqual(
                cv_regression_score(
                    np.array([1e308, 1e-100, 0.0]),
                    np.array([1e308, 0.0, 0.0]),
                    None,
                    "mae",
                ),
                ("mae_original_units", 1e-100 / 3),
            )

    def test_cv_large_residual_with_representable_root(self):
        target = np.array([1.7e308, 0.0, 0.0, 0.0])
        pred = -target
        with np.errstate(all="raise"):
            self.assertEqual(
                cv_regression_score(target, pred, None, "rmse")[1], 1.7e308
            )
            with self.assertRaisesRegex(ValueError, "finite float64"):
                cv_regression_score(target[:1], pred[:1], None, "rmse")

    def test_fold_statistics_preserve_mean_and_sd(self):
        self.assertEqual(
            cv_score_statistics(np.array([1e308, 1e308, 1e308])), (1e308, 0.0)
        )
        self.assertEqual(
            cv_score_statistics(np.array([-3e200, -2e200, -1e200])), (-2e200, 1e200)
        )

    def test_sqrt_rounds_at_normal_and_subnormal_midpoints(self):
        midpoint = Fraction((1 << 53) + 1, 1 << 53)
        self.assertEqual(_rounded_sqrt(midpoint**2), 1.0)
        midpoint = Fraction((1 << 53) + 3, 1 << 53)
        self.assertEqual(_rounded_sqrt(midpoint**2), 1.0 + 2.0**-51)
        smallest = Fraction(1, 1 << 1074)
        self.assertEqual(_rounded_sqrt((smallest / 2) ** 2), 0.0)
        self.assertEqual(_rounded_sqrt((3 * smallest / 2) ** 2), float(2 * smallest))
        self.assertEqual(_rounded_sqrt(smallest**2), float(smallest))

    def test_cv_keeps_residual_between_adjacent_floats(self):
        target = np.array([1.5, float.fromhex("0x1.ccccccccccccfp-1")])
        predicted = np.array([1.5, float.fromhex("0x1.cccccccccccd0p-1")])
        self.assertEqual(
            cv_regression_score(target, predicted, None, "mae"),
            ("mae_original_units", 2.0**-54),
        )
        self.assertEqual(
            cv_regression_score(target, predicted, None, "rmse"),
            ("rmse_original_units", math.sqrt(0.5) * 2.0**-53),
        )

    def test_cv_r2_near_constant_target(self):
        target = np.array([1.5, math.nextafter(1.5, 0.0)])
        predicted = np.array([1.5, 1.5])
        self.assertEqual(
            cv_regression_score(target, predicted, None, "r2"), ("r2", -1.0)
        )


if __name__ == "__main__":
    unittest.main()
