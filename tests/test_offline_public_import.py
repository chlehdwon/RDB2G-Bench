import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]
IMPORT_GUARD = """
import importlib.abc
import sys

BLOCKED = {
    "torch", "torch_frame", "torch_geometric", "relbench", "anthropic",
    "datasets", "huggingface_hub", "hf_xet", "sentence_transformers",
}
assert BLOCKED.isdisjoint(sys.modules)
attempts = []

class BlockOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            attempts.append(fullname)
            raise ModuleNotFoundError("unexpected optional import: " + fullname, name=fullname)

def reject_network(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise AssertionError("offline test attempted " + event)

sys.meta_path.insert(0, BlockOptionalImports())
if hasattr(sys, "addaudithook"):
    sys.addaudithook(reject_network)
else:
    import socket
    def reject_legacy(*args, **kwargs):
        raise AssertionError("offline test attempted a network call")
    socket.getaddrinfo = reject_legacy
    for operation in ("connect", "connect_ex", "sendto"):
        setattr(socket.socket, operation, reject_legacy)
"""


class OfflinePublicImportTests(unittest.TestCase):
    def assert_isolated_script(self, body):
        env = os.environ.copy()
        for var in ("RDB2G_CACHE_DIR", "HF_HUB_CACHE", "HF_XET_CACHE", "HF_DATASETS_CACHE"):
            env.pop(var, None)
        command = [sys.executable]
        if sys.flags.no_site:
            command.append("-S")
        command.extend(("-c", IMPORT_GUARD + textwrap.dedent(body)))
        proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_public_local_reader_with_and_without_default_download(self):
        self.assert_isolated_script("""
            from pathlib import Path
            from tempfile import TemporaryDirectory

            from rdb2g_bench.dataset.dataset import load_rdb2g_bench

            with TemporaryDirectory() as root:
                csv = Path(root) / "tables/rel-f1/driver-top3/hf/GraphSAGE/0.csv"
                csv.parent.mkdir(parents=True)
                csv.write_text("idx,test_metric,gnn,params,train_time\\n0,0.75,GraphSAGE,1000,2.5\\n",
                               encoding="utf-8")
                for kwargs in ({"download": False}, {}):
                    bench = load_rdb2g_bench(root, **kwargs)
                    assert bench.get_available() == {"rel-f1": {"driver-top3": ["GraphSAGE"]}}
                    result = bench["rel-f1"]["driver-top3"]["GraphSAGE"][0]
                    assert (result["test_metric"], result["params"], result["train_time"]) == (0.75, 1000, 2.5)
            assert not attempts, attempts
        """)

    def test_no_valid_local_data_still_raises_runtime_error(self):
        self.assert_isolated_script("""
            from tempfile import TemporaryDirectory
            from rdb2g_bench.dataset.dataset import load_rdb2g_bench

            with TemporaryDirectory() as root:
                try:
                    load_rdb2g_bench(root, download=False)
                except RuntimeError as exc:
                    assert str(exc) == f"No valid data found in {root}"
                else:
                    raise AssertionError("missing data was not reported")
            assert not attempts, attempts
        """)

    def test_opt_in_cache_is_initialized_before_hf_imports(self):
        self.assert_isolated_script("""
            from pathlib import Path
            from tempfile import TemporaryDirectory
            import os

            with TemporaryDirectory() as root:
                os.environ["RDB2G_CACHE_DIR"] = str(Path(root) / "unused" / ".." / "cache")
                os.environ["HF_HUB_CACHE"] = str(Path(root) / "custom-hub")
                os.environ["HF_DATASETS_CACHE"] = str(Path(root) / "custom-datasets")
                import rdb2g_bench

                assert os.environ["HF_HUB_CACHE"] == str(Path(root) / "custom-hub")
                assert os.environ["HF_DATASETS_CACHE"] == str(Path(root) / "custom-datasets")
                assert os.environ["HF_XET_CACHE"] == str(Path(root).resolve() / "cache/huggingface/xet")
                assert not (Path(root) / "cache").exists()
                assert not attempts, attempts
                assert BLOCKED.isdisjoint(sys.modules)
        """)

    def test_public_barrel_exports_and_explicit_missing_dependency(self):
        self.assert_isolated_script("""
            import importlib
            import rdb2g_bench as package

            assert package.__all__ == ["__version__", "__author__", "__email__",
                                       "benchmark", "common", "dataset"]
            assert set(package.__all__) <= set(dir(package))
            assert package.dataset is importlib.import_module("rdb2g_bench.dataset")
            from rdb2g_bench import common, dataset
            assert package.dataset is dataset
            assert package.common is common is importlib.import_module("rdb2g_bench.common")
            assert dataset.__all__ == ["models", "run_gnn_node_worker",
                                       "run_idgnn_link_worker", "integrate_edge_tf"]
            assert set(dataset.__all__) <= set(dir(dataset))
            assert not attempts, attempts
            assert "rdb2g_bench.benchmark" not in sys.modules

            try:
                from rdb2g_bench.dataset import run_gnn_node_worker
            except ModuleNotFoundError as exc:
                assert exc.name == "torch", exc
            else:
                raise AssertionError("an explicit training import hid a missing dependency")
            assert attempts == ["torch"], attempts
        """)
