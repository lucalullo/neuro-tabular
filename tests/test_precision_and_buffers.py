"""Arithmetic and transform contracts without model training."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from neurotabular._regression_metrics import public_r2
from neurotabular.inspection import _performance
from neurotabular.preprocessing import TabularPreprocessor


class PrecisionTests(unittest.TestCase):
    def test_adjacent_levels(self):
        pair = np.array([1.0, np.nextafter(1.0, 2.0)])
        for weight, expected in ((None, -1.0), ([1, 2], -2.0)):
            self.assertEqual(public_r2(pair, np.ones(2), weight), expected)

    def test_constant_effective_target(self):
        for y, w in (([0.1] * 3, None), ([3.0, 0.1, 0.1, 0.1], [0, 1, 1, 1])):
            target = np.array(y)
            self.assertEqual(public_r2(target, np.full(len(y), 0.11), w), 0.0)
            self.assertEqual(public_r2(target, target, w), 1.0)

    def test_loss_before_reduction(self):
        y = np.full(3, 0.1)
        pred = y.copy()
        pred[1] = np.nextafter(0.1, 0.0)
        score, metric = _performance(SimpleNamespace(predict=lambda x: pred), y)
        self.assertEqual(metric, "mae")
        self.assertEqual(score(y), -4.625929269271485e-18)
        large = np.finfo(float).max
        score, _ = _performance(
            SimpleNamespace(predict=lambda x: -x), np.array([large, 0.0])
        )
        self.assertEqual(score(np.array([large, 0.0])), -large)

    def test_empty_frequency_owns_numeric_output(self):
        frame = pd.DataFrame({"n": [2.0, np.nan, 3.0]})
        state = TabularPreprocessor(use_category_frequency=True)
        state.is_fitted_ = True
        state.feature_names_ = state.numeric_features_ = ["n"]
        state.categorical_features_ = []
        state.numeric_medians_ = state.numeric_centers_ = np.array([2.0])
        state.numeric_scales_ = np.ones(1)
        result = state.transform(frame).numerical
        self.assertTrue(result.flags.owndata and result.flags.c_contiguous)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, [[0, 0], [0, 1], [1, 0]])
        result[0, 0] = 9
        self.assertEqual(frame.iloc[0, 0], 2.0)
