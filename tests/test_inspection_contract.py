"""Pure contracts. No training or network calls are needed here."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from neurotabular import inspection, memory
from neurotabular._regression_memory import selected_mode
from neurotabular.regressor import NeuroTabularRegressor


class InspectionContract(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            _preprocessor_=SimpleNamespace(feature_names_=["a", "b"]),
            _model_=None,
            classes_=np.array(["cat", "dog"]),
        )
        self.frame = pd.DataFrame({"b": [0, 1], "a": [1, 0]}, index=[4, 4])

    def test_components(self):
        self.assertEqual(inspection._component(self.model, None), 1)
        self.assertEqual(inspection._component(self.model, "cat"), 0)
        self.model.classes_ = np.array([4, 8, 9])
        self.assertEqual(inspection._component(self.model, 8), 1)
        for label in (None, 1, [4]):
            with self.assertRaises(ValueError):
                inspection._component(self.model, label)
        del self.model.classes_
        self.assertIsNone(inspection._component(self.model, None))
        with self.assertRaises(ValueError):
            inspection._component(self.model, 8)

    def test_reject_invalid_groups_and_alignment(self):
        for groups in ({}, {"a": ["b"], "b": ["b"]}, {"bad": ["c"]}):
            with self.assertRaises(ValueError):
                inspection.permutation_importance(
                    self.model, self.frame, [1, 0], groups=groups
                )
        with self.assertRaisesRegex(ValueError, "index"):
            inspection.permutation_importance(self.model, self.frame, pd.Series([1, 0]))

    def test_two_successive_grids_per_position(self):
        visited = []

        def grids(model, X, *, baseline, label, steps):
            visited.append((steps, X["a"].tolist()))
            drift = X["b"] * (0.03 if steps == 256 else 0)
            return {
                "contributions": X[["a", "b"]].astype(float),
                "label": "dog",
                "baseline": 0.0,
                "prediction": X.sum(axis=1),
                "residual": X["a"] * 0,
                "grid_drift": drift,
            }

        with patch.object(inspection, "_integrate", grids):
            detail = inspection.explain(
                self.model, self.frame, baseline=self.frame.iloc[:1]
            )
        self.assertEqual(
            visited, [(128, [1, 0]), (256, [1, 0]), (512, [0]), (1024, [0])]
        )
        self.assertEqual(detail["intervals"].tolist(), [256, 1024])
        pd.testing.assert_frame_equal(
            detail["contributions"], self.frame[["a", "b"]].astype(float)
        )

    def test_unstable_rows_are_not_silently_returned(self):
        row = self.frame.iloc[:1]
        failed = {
            "baseline": 0.0,
            "label": "cat",
            "contributions": row,
            "prediction": row.a,
            "residual": row.a,
            "grid_drift": row.a,
        }
        with (
            patch.object(inspection, "_integrate", return_value=failed) as grid,
            self.assertRaisesRegex(ArithmeticError, "positions"),
        ):
            inspection.explain(self.model, row, baseline=row)
        self.assertEqual(grid.call_count, 5)

    def test_group_order_metric_and_no_input_writes(self):
        source = self.frame.copy(deep=True)
        seen = []

        def loss_changes(frame):
            self.assertTrue((frame["a"] + frame["b"] == 1).all())
            seen.append(tuple(frame["a"]))
            return -float(frame["a"].iloc[0])

        with patch.object(
            inspection, "_performance", return_value=(loss_changes, "mae")
        ):
            table = inspection.permutation_importance(
                self.model, self.frame, [1, 0], repeats=4, groups={"joint": ["a", "b"]}
            )
        self.assertEqual(len(seen), 5)
        self.assertEqual(table.attrs["baseline_loss"], 1.0)
        self.assertEqual(table.attrs["metric"], "mae")
        self.assertEqual(
            table.at["joint", "importance"], np.mean([r[0] - 1 for r in seen[1:]])
        )
        pd.testing.assert_frame_equal(self.frame, source)

    def test_reference_and_schema_checked_before_integration(self):
        for baseline in (self.frame, self.frame.iloc[:0], self.frame[["a"]]):
            with self.assertRaises(ValueError):
                inspection.explain(self.model, self.frame, baseline=baseline)
        with self.assertRaises(ValueError):
            inspection.permutation_importance(
                self.model, self.frame, [1, 0], repeats=True
            )

    def test_binary_class_is_fixed_across_grids(self):
        row = self.frame.iloc[:1]
        one = {
            "baseline": 0.0,
            "label": "cat",
            "contributions": row,
            "prediction": row.a,
            "residual": row.b,
            "grid_drift": row.b,
        }
        with (
            patch.object(
                inspection, "_integrate", side_effect=[one, dict(one, label="dog")]
            ),
            self.assertRaisesRegex(ArithmeticError, "Reference"),
        ):
            inspection.explain(self.model, row, baseline=row)

    def test_bounded_request_is_reset_on_exception(self):
        def stop(estimator, frame):
            self.assertEqual(selected_mode(), "bounded")
            raise ValueError("schema")

        estimator = NeuroTabularRegressor()
        estimator.device_ = "cpu"
        with (
            patch.object(NeuroTabularRegressor, "_predict_values", stop),
            self.assertRaisesRegex(ValueError, "schema"),
        ):
            memory.predict_bounded(estimator, self.frame)
        self.assertIsNone(selected_mode())
        with self.assertRaises(TypeError):
            memory.predict_bounded(self.model, self.frame)
