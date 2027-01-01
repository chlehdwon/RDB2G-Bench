"""Exercise the actual benchmark entry point without downloading or training."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PKG = "rdb2g_bench"
BENCH = f"{PKG}.benchmark"


def run_fixture(root, num_runs):
    """Load real wrapper/engine/ranking; stub only heavyweight boundaries."""
    def stub(name, **values):
        module = ModuleType(name)
        module.__dict__.update(values)
        sys.modules[name] = module
        return module

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    measured = pd.DataFrame({"idx": [3, 7], "test_metric": [0.25, 0.75]})
    seeds = []

    def select_low(**kwargs):
        return {"method": "Random Heuristic", "selected_graph_id": 3,
                "actual_y_perf_of_selected": measured.loc[0, "test_metric"],
                "performance_trajectory": [(0, 0.25), (1, 0.75)]}

    with patch.dict(sys.modules), patch.object(torch.cuda, "is_available", return_value=False):
        for package in (PKG, BENCH, f"{BENCH}.baselines", f"{PKG}.common", f"{PKG}.common.search_space"):
            stub(package, __path__=[])
        stub("relbench", datasets=None, tasks=None)
        stub("relbench.base", TaskType=SimpleNamespace(BINARY_CLASSIFICATION="classification"),
             BaseTask=object, Dataset=object)
        stub("relbench.modeling.graph", make_pkey_fkey_graph=lambda *a, **kw: (object(), {}))
        stub("relbench.modeling.utils", get_stype_proposal=lambda db: {})
        stub("torch_frame", stype=lambda name: name)
        stub("torch_frame.config.text_embedder", TextEmbedderConfig=SimpleNamespace)
        stub("torch_geometric.seed", seed_everything=seeds.append)
        stub("pooch", Pooch=object)
        cache = load(f"{PKG}.common.cache", "rdb2g_bench/common/cache.py")
        cache.get_dataset = lambda *a, **kw: SimpleNamespace(get_db=lambda: object())
        cache.get_task = lambda *a, **kw: SimpleNamespace(task_type="classification", entity_table="dummy")
        stub(f"{BENCH}.dataset", PerformancePredictionDataset=lambda **kw: SimpleNamespace(
            df_result_group=measured, target_col="test_metric", full_graph_id=None))
        stub(f"{BENCH}.micro_action", MicroActionSet=SimpleNamespace)
        stub(f"{PKG}.common.text_embedder", GloveTextEmbedding=SimpleNamespace)
        stub(f"{PKG}.common.search_space.gnn_search_space", GNNNodeSearchSpace=object, IDGNNLinkSearchSpace=object)
        for module, functions in {
            "ea": ["evolutionary_heuristic_analysis"],
            "greedy": ["forward_greedy_heuristic_analysis", "backward_greedy_heuristic_analysis",
                       "random_greedy_heuristic_analysis"],
            "rl": ["rl_heuristic_analysis"],
            "bo": ["bayesian_optimization_analysis"],
        }.items():
            stub(f"{BENCH}.baselines.{module}", **dict.fromkeys(functions, None))
        stub(f"{BENCH}.baselines.random", random_heuristic_analysis=select_low)
        load(f"{BENCH}.baselines.utils", "rdb2g_bench/benchmark/baselines/utils.py")
        load(f"{BENCH}.benchmark", "rdb2g_bench/benchmark/benchmark.py")
        wrapper = load(f"{BENCH}.bench_runner", "rdb2g_bench/benchmark/bench_runner.py")
        result = wrapper.run_benchmark(dataset="offline", task="fixture", method="random",
                                       num_runs=num_runs, seed=42, budget_percentage=0.10,
                                       cache_dir=str(root / "cache"), result_dir=str(root / "results"))
    return result, seeds


class BenchmarkReturnTests(unittest.TestCase):
    def test_documented_results_and_trajectory_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, seeds = run_fixture(root, 2)
            self.assertEqual(seeds, [42, 43])
            csv_dir = root / "results/benchmark/offline/fixture/hf/GraphSAGE"
            trajectory = pd.read_csv(csv_dir / "avg_trajectory_Random_Heuristic_GraphSAGE_2runs.csv")
            self.assertEqual(trajectory["Avg_Performance"].tolist(), [0.25, 0.75])
            self.assertEqual(trajectory["Budget_Percent"].tolist(), [5, 10])
            self.assertEqual(trajectory["Num_Runs"].tolist(), [2, 2])
            for filename in ("all_methods_trajectories", "performance_summary"):
                self.assertTrue((csv_dir / f"{filename}_GraphSAGE_2runs.csv").is_file())

            # Exactly the documented .items() usage and independently computed values.
            rows = {name: (stats["avg_actual_y_perf_of_selected"],
                           stats["selected_graph_ids_runs"], stats["total_samples_overall"],
                           stats["avg_rank_position_overall"], stats["avg_percentile_overall"])
                    for name, stats in result.items()}
            best = "Actual Best (Overall Dataset)"
            random = "Random Heuristic"
            self.assertEqual(list(rows), [best, random])
            self.assertEqual(rows, {best: (0.75, [7, 7], 2, 1, 50.0),
                                    random: (0.25, [3, 3], 2, 2, 100.0)})

    def test_no_runs_returns_empty_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            result, seeds = run_fixture(Path(directory), 0)
            self.assertEqual(seeds, [])
            self.assertEqual(result, {})
