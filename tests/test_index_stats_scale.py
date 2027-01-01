"""Stats semantics for ordinary finite NumPy inputs and fallback dtypes."""
import importlib.util
import math
from pathlib import Path
import statistics
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "rdb2g_scale_precomputed_loader", ROOT / "rdb2g_bench/dataset/dataloader.py"
)
LOADER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOADER)


class IndexAggregationTests(unittest.TestCase):
    def test_complete_statistics_and_missing_columns(self):
        frame = pd.DataFrame({
            "idx": [5, 5, 5], "seed": [0, 1, 2], "params": [100, 103, 105],
            "train_time": [1.5, 2.0, 2.5], "metric": [0.5, 0.625, 0.75],
            "nullable_metric": pd.array([0.625, None, None], dtype="Float64"),
            "nullable_params_like": pd.array([6, None, 10], dtype="Int64"),
            "all_missing": [np.nan] * 3, "label": ["1", "2", "3"],
            "infinite_metric": [np.inf] * 3,
        })
        result = LOADER.IndexAccessor(frame, "fixture", "metric", "GIN", 5)
        self.assertEqual(list(result.stats), [
            "params", "train_time", "metric_mean", "metric_std",
            "nullable_metric_mean", "nullable_metric_std", "nullable_params_like_mean",
            "nullable_params_like_std", "infinite_metric_mean", "infinite_metric_std",
        ])
        expected = {
            "params": 102, "train_time": 2.0, "metric_mean": 0.625,
            "metric_std": statistics.stdev([0.5, 0.625, 0.75]),
            "nullable_metric_mean": 0.625, "nullable_metric_std": 0.0,
            "nullable_params_like_mean": 8.0,
            "nullable_params_like_std": statistics.stdev([6, 10]),
            "infinite_metric_mean": float("inf"),
        }
        for key, value in expected.items():
            self.assertEqual(result[key], value)
            self.assertIs(type(result[key]), type(value))
        self.assertTrue(math.isnan(result["infinite_metric_std"]))
        with self.assertRaisesRegex(KeyError, "Column 'all_missing' not found"):
            result["all_missing"]

    def test_laziness_raw_rows_and_cache_locality(self):
        data = pd.DataFrame({
            "idx": [0, 1, 0, 0], "gnn": ["GIN", "GIN", "GIN", "SAGE"],
            "metric": [0.125, 7.0, 0.25, 8.0], "seed": [0, 0, 1, 0],
        }, index=[11, 13, 12, 14])
        task = LOADER.TaskAccessor(data, "fixture", "metric")
        gnn = task["GIN"]
        a = gnn[0]
        self.assertEqual(list(a.data.index), [11, 12])
        a.data.loc[11, "metric"] = 0.75
        self.assertEqual(a["metric"], 0.5)
        cache = a.stats
        a.data.loc[11, "metric"] = 1.0
        self.assertEqual(a["metric"], 0.5)
        self.assertIs(cache, a.stats)
        self.assertIsNot(cache, gnn[0].stats)
        self.assertEqual(gnn[0]["metric"], 0.1875)
        self.assertEqual(task["SAGE"][0]["metric"], 8.0)
