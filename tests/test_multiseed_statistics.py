import csv
import importlib.util
from pathlib import Path
from statistics import mean, stdev
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "rdb2g_multiseed_loader", ROOT / "rdb2g_bench/dataset/dataloader.py"
)
LOADER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOADER)

FIELDS = (
    "idx", "gnn", "test_metric", "valid_metric", "singleton_metric",
    "unavailable_metric", "params", "train_time", "valid_time",
)
SEEDS = (2, 7, 19)
TARGET = (
    (11, "GraphSAGE", 0.25, 0.25, None, None, 100, 1.0, 0.5),
    (11, "GraphSAGE", 0.50, None, 0.75, None, 200, 2.0, 1.0),
    (11, "GraphSAGE", 0.75, 0.75, None, None, 300, 3.0, 1.5),
)
OTHER_GRAPH = (
    (29, "GraphSAGE", 0.00, 0.00, None, None, 600, 4.0, 2.0),
    (29, "GraphSAGE", 0.00, 0.00, None, None, 600, 4.0, 2.0),
    (29, "GraphSAGE", 0.25, 0.25, None, None, 600, 4.0, 2.0),
)
OTHER_MODEL = (
    (11, "GIN", 1.00, 1.00, None, None, 900, 8.0, 3.0),
    (11, "GIN", 0.75, 1.00, None, None, 900, 8.0, 3.0),
    (11, "GIN", 1.00, 1.00, None, None, 900, 8.0, 3.0),
)
OTHER_MODEL_GRAPH = (
    (29, "GIN", 0.75, 1.00, None, None, 800, 6.0, 4.0),
    (29, "GIN", 1.00, 1.00, None, None, 800, 6.0, 4.0),
    (29, "GIN", 1.00, 1.00, None, None, 800, 6.0, 4.0),
)


class MultiseedStatisticsTests(unittest.TestCase):
    def load_task(self, *, with_foreign_rows=True, reverse=False):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        tables = root / "tables/rel-f1/driver-top3/hf"
        models = {"GraphSAGE": (TARGET, OTHER_GRAPH) if with_foreign_rows else (TARGET,)}
        if with_foreign_rows:
            models["GIN"] = (OTHER_MODEL, OTHER_MODEL_GRAPH)
        seed_indices = range(len(SEEDS))
        if reverse:
            seed_indices = reversed(seed_indices)
        for i in seed_indices:
            for model, graph_rows in models.items():
                directory = tables / model
                directory.mkdir(parents=True, exist_ok=True)
                rows = [graph[i] for graph in graph_rows]
                if reverse:
                    rows.reverse()
                with (directory / f"{SEEDS[i]}.csv").open("w", newline="", encoding="utf-8") as csv_file:
                    writer = csv.writer(csv_file)
                    writer.writerow(FIELDS)
                    writer.writerows(rows)
        bench = LOADER.RDB2GBench(root)
        return bench["rel-f1"]["driver-top3"]

    def assert_seed_metric(self, result, metric, values):
        self.assertAlmostEqual(result[f"{metric}_mean"], mean(values), places=12)
        self.assertEqual(result[metric], result[f"{metric}_mean"])
        self.assertAlmostEqual(result[f"{metric}_std"], stdev(values), places=12)

    def test_across_seed_sample_spread_and_auxiliary_means(self):
        result = self.load_task(with_foreign_rows=False)["GraphSAGE"][11]
        self.assert_seed_metric(result, "test_metric", (0.25, 0.50, 0.75))
        self.assertEqual(result["params"], mean((100, 200, 300)))
        self.assertIsInstance(result["params"], int)
        self.assertEqual(result["train_time"], mean((1.0, 2.0, 3.0)))
        self.assertEqual(result["valid_time"], mean((0.5, 1.0, 1.5)))
        for identifier in ("idx", "seed"):
            for suffix in ("", "_mean", "_std"):
                key = identifier + suffix
                with self.subTest(key=key):
                    self.assertNotIn(key, result.stats)
                    with self.assertRaises(KeyError):
                        result[key]

    def test_missing_observations_are_not_zero_or_reported_stats(self):
        result = self.load_task(with_foreign_rows=False)["GraphSAGE"][11]
        self.assert_seed_metric(result, "valid_metric", (0.25, 0.75))
        self.assertEqual(result["singleton_metric"], 0.75)
        self.assertEqual(result["singleton_metric_mean"], 0.75)
        self.assertEqual(result["singleton_metric_std"], 0.0)
        for key in ("unavailable_metric", "unavailable_metric_mean", "unavailable_metric_std"):
            with self.subTest(key=key):
                self.assertNotIn(key, result.stats)
                with self.assertRaises(KeyError):
                    result[key]

    def test_foreign_model_and_graph_do_not_change_target_statistics(self):
        alone = self.load_task(with_foreign_rows=False)["GraphSAGE"][11]
        mixed = self.load_task()
        self.assertEqual(mixed.get_available_gnns(), ["GIN", "GraphSAGE"])
        self.assertEqual(mixed["GraphSAGE"].get_available_indices(), [11, 29])
        target = mixed["GraphSAGE"][11]
        # Check the actual scientific value as well as the full invariance.
        self.assertEqual(target["test_metric"], 0.50)
        self.assertEqual(alone.stats, target.stats)
        self.assert_seed_metric(mixed["GIN"][11], "test_metric", (1.00, 0.75, 1.00))
        self.assert_seed_metric(mixed["GraphSAGE"][29], "test_metric", (0.00, 0.00, 0.25))

    def test_reversing_csv_rows_and_seed_creation_keeps_aggregates(self):
        forward = self.load_task()
        reversed_input = self.load_task(reverse=True)
        for model in ("GraphSAGE", "GIN"):
            for idx in (11, 29):
                with self.subTest(model=model, idx=idx):
                    original = forward[model][idx].stats
                    reversed_stats = reversed_input[model][idx].stats
                    self.assertEqual(original.keys(), reversed_stats.keys())
                    for key in original:
                        self.assertAlmostEqual(original[key], reversed_stats[key], places=12)


if __name__ == "__main__":
    unittest.main()
