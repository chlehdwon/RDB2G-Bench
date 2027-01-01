#!/usr/bin/env python3
"""Fetch exactly the locked public RDB2G-Bench cohort and verify its Git objects."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION = "9811321756c8019e4ecc09d7b71cffc1952c4539"
GROUP = "RDB2G-Bench/rel-f1/driver-top3/GraphSAGE"
API = f"https://huggingface.co/api/datasets/kaistdata/RDB2G-Bench/tree/{REVISION}/{GROUP}"
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache" / "tables" / "rel-f1" / "driver-top3" / "replay" / "GraphSAGE"


def get(uri):
    with urllib.request.urlopen(uri, timeout=35) as response:
        return response.read()


def acquire():
    CACHE.mkdir(parents=True, exist_ok=True)
    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    index_bytes = get(API)
    index = json.loads(index_bytes)
    by_name = {Path(x["path"]).name: x for x in index}
    names = [f"{seed}.csv" for seed in range(15)]
    if len(index) != 15 or set(by_name) != set(names):
        raise ValueError("Pinned API does not list exactly the 15 frozen files")
    (evidence / "hf_tree.json").write_bytes(index_bytes)

    def fetch(name):
        info = by_name[name]
        if info["type"] != "file" or info["path"] != f"{GROUP}/{name}":
            raise ValueError(f"Unexpected path or type for {name}")
        uri = f"https://huggingface.co/datasets/kaistdata/RDB2G-Bench/resolve/{REVISION}/{info['path']}"
        data = get(uri)
        oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
        if len(data) != info["size"] or oid != info["oid"]:
            raise ValueError(f"Size/Git object discrepancy for {name}")
        target = CACHE / name
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError(f"Existing cache differs from authenticated source data for {name}")
        else:
            target.write_bytes(data)
            target.chmod(0o444)
        return {"filename": name, "bytes": len(data), "git_blob_oid": oid,
                "sha256": hashlib.sha256(data).hexdigest(), "source_url": uri}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fetch, names))
    manifest = {"schema_version": 1, "dataset": "kaistdata/RDB2G-Bench",
                "revision": REVISION, "license": "MIT", "tree_source_url": API,
                "files": rows, "total_bytes": sum(r["bytes"] for r in rows)}
    (evidence / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    acquire()
