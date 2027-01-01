#!/usr/bin/env python3
"""Offline, opt-in replay of the pinned RDB2G-Bench README result-table cohort."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
from unittest.mock import patch

from acquire_replay import API, GROUP, REVISION

COMMIT = "b31db992c3cdc3d72b868cccc340e144e95bcf6d"
DATASET, TASK, MODEL = "rel-f1", "driver-top3", "GraphSAGE"
RELATIVE = Path("tables") / DATASET / TASK / "replay" / MODEL
METRICS = ("train_metric", "valid_metric", "test_metric")
ROOT = Path(__file__).resolve().parent
ABS_TOL, REL_TOL = 1e-10, 1e-12


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()


def check_bytes(data, receipt):
    if (len(data), git_blob(data), hashlib.sha256(data).hexdigest()) != (
        receipt["bytes"], receipt["git_blob_oid"], receipt["sha256"]
    ):
        raise ValueError(f"Data receipt mismatch: {receipt['filename']}")


def verify_cache(cache, manifest, tree):
    names = {f"{i}.csv" for i in range(15)}
    assert manifest["revision"] == REVISION and manifest["tree_source_url"] == API
    entries = {Path(row["path"]).name: row for row in tree}
    receipts = {r["filename"]: r for r in manifest["files"]}
    assert len(receipts) == len(manifest["files"]) == len(entries) == len(tree) == 15
    assert set(receipts) == set(entries) == names
    assert {p.name for p in (cache / RELATIVE).glob("*.csv")} == names
    assert manifest["total_bytes"] == sum(r["bytes"] for r in receipts.values())
    for name, receipt in receipts.items():
        row = entries[name]
        assert row["type"] == "file" and row["path"] == f"{GROUP}/{name}"
        assert row["size"] == receipt["bytes"] and row["oid"] == receipt["git_blob_oid"]
        assert receipt["source_url"] == f"https://huggingface.co/datasets/kaistdata/RDB2G-Bench/resolve/{REVISION}/{GROUP}/{name}"
        check_bytes((cache / RELATIVE / name).read_bytes(), receipt)
    return receipts


def oracle(paths):
    graphs, by_idx, invalid = defaultdict(set), defaultdict(dict), []
    missing_headers = []
    for path in paths:
        seed = int(path.stem)
        reader = csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8")))
        assert reader.fieldnames is not None
        assert len(set(reader.fieldnames)) == len(reader.fieldnames)
        for metric in METRICS:
            if metric not in reader.fieldnames:
                missing_headers.append([seed, metric])
        for row in reader:
            assert None not in row
            idx = int(row["idx"])
            # Native accessor labels rows by directory and filename; verify
            # that these agree with the labels embedded in the source bytes.
            assert int(row["seed"]) == seed
            assert (row["dataset"], row["task"], row["gnn"]) == (DATASET, TASK, MODEL)
            assert seed not in by_idx[idx], f"Duplicate (idx, seed): {(idx, seed)}"
            assert row["graph"], f"Empty graph name for {(idx, seed)}"
            graphs[idx].add(row["graph"])
            parsed = {}
            for metric in METRICS:
                s = row.get(metric)
                try:
                    value = float(s)
                except (TypeError, ValueError):
                    value = math.nan
                if math.isfinite(value):
                    parsed[metric] = value
                else:
                    invalid.append({"idx": idx, "seed": seed, "metric": metric, "raw": s,
                                    "kind": "missing" if s is None or not s.strip() else "nonfinite_or_nonnumeric"})
            by_idx[idx][seed] = parsed
    ambiguous = {idx: sorted(g) for idx, g in graphs.items() if len(g) != 1}
    complete = {}
    for idx, seed_rows in sorted(by_idx.items()):
        if idx in ambiguous:
            continue
        values = {}
        for metric in METRICS:
            found = [x[metric] for x in seed_rows.values() if metric in x]
            n = len(found)
            if n:
                values[metric] = {"n": n, "mean": math.fsum(found) / n,
                                  "sd": statistics.stdev(found) if n > 1 else 0.0}
        complete[idx] = values
    return complete, by_idx, graphs, invalid, missing_headers, ambiguous


def check_close(a, b):
    assert math.isfinite(a) and math.isfinite(b), (a, b)
    error = abs(a - b)
    tolerance = ABS_TOL + REL_TOL * abs(b)
    assert error <= tolerance, (a, b, tolerance)
    return error


def compare(native, reference):
    report = {"checks_passed": 0, "max_absolute_delta": 0.0, "idx_0": {}, "rows": []}
    for idx, metrics in reference.items():
        accessor = native[idx]
        for metric, record in metrics.items():
            native_values = {"mean": accessor[metric + "_mean"], "mean_alias": accessor[metric],
                             "sd": accessor[metric + "_std"]}
            deltas = {k: check_close(x, record["sd" if k == "sd" else "mean"])
                      for k, x in native_values.items()}
            report["checks_passed"] += len(deltas)
            report["max_absolute_delta"] = max(report["max_absolute_delta"], *deltas.values())
            report["rows"].append({"idx": idx, "metric": metric, "seed_count": record["n"],
                                   "oracle_mean": record["mean"], "oracle_sd": record["sd"],
                                   "native_mean": native_values["mean"],
                                   "native_mean_alias": native_values["mean_alias"],
                                   "native_sd": native_values["sd"],
                                   "max_absolute_delta": max(deltas.values())})
            if idx == 0:
                report["idx_0"][metric] = record
    return report


def get_native(cache, source, reverse=False):
    loader = source / "rdb2g_bench" / "dataset" / "dataloader.py"
    module_spec = importlib.util.spec_from_file_location("pinned_rdb2g_dataloader", loader)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    original_glob = Path.glob
    observed_seed_order = []

    def enumerate_csv(path, pattern):
        values = list(original_glob(path, pattern))
        if path == cache / RELATIVE and pattern == "*.csv":
            values = sorted(values, key=lambda v: int(v.stem), reverse=reverse)
            observed_seed_order.extend(int(p.stem) for p in values)
        return iter(values)

    with patch.object(Path, "glob", enumerate_csv):
        bench = module.RDB2GBench(cache)
    assert bench.get_available() == {DATASET: {TASK: [MODEL]}}
    assert bench[DATASET][TASK].get_available_gnns() == [MODEL]
    return bench[DATASET][TASK][MODEL], observed_seed_order


def negative_control(paths, receipts, baseline):
    source_path = next(p for p in paths if p.stem == "0")
    with tempfile.TemporaryDirectory(prefix="rdb2g-replay-control-") as temp:
        changed = Path(temp) / "0.csv"
        shutil.copyfile(source_path, changed)
        with changed.open("r", newline="") as st:
            reader = csv.DictReader(st)
            fields, rows = reader.fieldnames, list(reader)
        row = next(r for r in rows if r["idx"] == "0")
        old = float(row["test_metric"])
        row["test_metric"] = str(old + 0.125)
        with changed.open("w", newline="") as st:
            writer = csv.DictWriter(st, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        digest_rejected = False
        try:
            check_bytes(changed.read_bytes(), receipts["0.csv"])
        except ValueError:
            digest_rejected = True
        assert digest_rejected
        mutated, *_ = oracle([changed if p == source_path else p for p in paths])
        old_mean, new_mean = baseline[0]["test_metric"]["mean"], mutated[0]["test_metric"]["mean"]
        assert new_mean != old_mean
        check_close(new_mean - old_mean, (float(row["test_metric"]) - old) / baseline[0]["test_metric"]["n"])
    return {"idx": 0, "seed": 0, "metric": "test_metric", "old_observation": old,
            "new_observation": float(row["test_metric"]), "original_oracle_mean": old_mean,
            "mutated_oracle_mean": new_mean, "digest_rejected": digest_rejected, "temporary_copy_only": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "worktree")
    p.add_argument("--cache", type=Path, default=ROOT / "cache")
    p.add_argument("--manifest", type=Path, default=ROOT / "evidence" / "cohort_manifest.json")
    p.add_argument("--tree", type=Path, default=ROOT / "evidence" / "hf_tree.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    source, cache = args.source.resolve(), args.cache.resolve()
    assert subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() == COMMIT
    subprocess.run(["git", "-C", source, "diff", "--exit-code", "HEAD", "--",
                    "rdb2g_bench/dataset/dataloader.py"], check=True)
    receipts = verify_cache(cache, json.loads(args.manifest.read_bytes()), json.loads(args.tree.read_bytes()))
    paths = [cache / RELATIVE / f"{i}.csv" for i in range(15)]
    reference, rows, graphs, invalid, missing_headers, ambiguous = oracle(paths)
    reversed_reference, reversed_rows, reversed_graphs, *_ = oracle(reversed(paths))
    assert (rows, graphs) == (reversed_rows, reversed_graphs)
    oracle_order_delta = max(check_close(record[key], reversed_reference[idx][metric][key])
                             for idx, metrics in reference.items() for metric, record in metrics.items()
                             for key in ("mean", "sd"))
    native, order = get_native(cache, source)
    reverse_native, reverse_order = get_native(cache, source, reverse=True)
    assert order == list(range(15)) and reverse_order == order[::-1]
    assert native.get_available_indices() == reverse_native.get_available_indices() == sorted(rows)
    present = {idx: sorted(v) for idx, v in rows.items()}
    absent = {idx: sorted(set(range(15)) - set(v)) for idx, v in present.items() if len(v) != 15}
    report = compare(native, reference)
    reversed_report = compare(reverse_native, reversed_reference)
    native_order_delta = max(check_close(a[k], b[k])
                             for a, b in zip(report["rows"], reversed_report["rows"], strict=True)
                             for k in ("native_mean", "native_mean_alias", "native_sd"))
    assert report["checks_passed"] == reversed_report["checks_passed"]
    observation_control = negative_control(paths, receipts, reference)
    # Remains true after the oracle and native tests including mutation.
    verify_cache(cache, json.loads(args.manifest.read_bytes()), json.loads(args.tree.read_bytes()))
    result = {"dataset_revision": REVISION, "source_commit": COMMIT, "python": platform.python_version(),
              "cohort": [DATASET, TASK, MODEL], "signed_source_manifest": False, "verified_file_count": len(receipts),
              "cohort_bytes": sum(r["bytes"] for r in receipts.values()),
              "configuration_count": len(rows), "total_rows": sum(map(len, rows.values())),
              "idx_0_graph": sorted(graphs[0]), "idx_0_seed_count": len(rows[0]),
              "seed_support_by_idx": present, "absent_seeds_by_idx": absent,
              "seed_support_histogram": dict(sorted(Counter(map(len, present.values())).items())),
              "ambiguous_graph_identity": ambiguous, "invalid_observations": invalid,
              "missing_metric_headers": missing_headers, "duplicate_idx_seed_count": 0,
              "tolerances": {"absolute": ABS_TOL, "relative": REL_TOL},
              "comparisons": report, "reverse_order_checks_passed": reversed_report["checks_passed"],
              "ordering_control": {"forward_seed_order": order, "reversed_seed_order": reverse_order,
                                   "oracle_max_absolute_delta": oracle_order_delta,
                                   "native_max_absolute_delta": native_order_delta},
              "numeric_mutation_control": observation_control,
              "units": "raw source metric units; no rescaling",
              "claim_scope": "released seed tables only; no model training, published metric or predictions reproduced"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"report": str(args.out), "rows": result["total_rows"],
                      "configurations": result["configuration_count"],
                      "passed_comparisons": report["checks_passed"],
                      "max_absolute_delta": report["max_absolute_delta"], "idx_0": report["idx_0"]},
                     indent=2))


if __name__ == "__main__":
    main()
