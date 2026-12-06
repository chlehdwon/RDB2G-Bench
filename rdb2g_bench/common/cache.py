"""Opt-in local cache for every download RDB2G-Bench makes.

Set the ``RDB2G_CACHE_DIR`` environment variable to keep all downloads in one
folder instead of the home directory (e.g. ``export RDB2G_CACHE_DIR=./.cache``):

- ``<dir>/relbench``: raw RelBench databases and task tables
- ``<dir>/relbench_examples``: materialized graphs and schema types
- ``<dir>/huggingface``: pre-computed results and the GloVe text embedder

When it is unset, every library keeps its usual cache location.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pooch
from relbench import datasets as rb_datasets
from relbench import tasks as rb_tasks
from relbench.base import BaseTask, Dataset

CACHE_ENV_VAR = "RDB2G_CACHE_DIR"
DEFAULT_GRAPH_CACHE_DIR = "~/.cache/relbench_examples"


def get_cache_root() -> Optional[Path]:
    """Return the folder set in ``RDB2G_CACHE_DIR``, or None when it is unset."""
    value = os.environ.get(CACHE_ENV_VAR)
    return Path(value).expanduser().resolve() if value else None


def resolve_graph_cache_dir(cache_dir: Optional[str] = None) -> str:
    """Graph cache folder: the explicit argument, then ``RDB2G_CACHE_DIR``, then the default."""
    if cache_dir is not None:
        return cache_dir
    root = get_cache_root()
    return str(root / "relbench_examples") if root else DEFAULT_GRAPH_CACHE_DIR


def resolve_hf_cache_dir(subdir: str, cache_dir: Optional[str] = None) -> Optional[str]:
    """Hugging Face cache folder; None keeps Hugging Face's own default."""
    if cache_dir is not None:
        return cache_dir
    root = get_cache_root()
    return str(root / "huggingface" / subdir) if root else None


def get_dataset(name: str, download: bool = False) -> Dataset:
    """Drop-in for ``relbench.datasets.get_dataset`` that honours ``RDB2G_CACHE_DIR``."""
    root = get_cache_root()
    if root is None:
        return rb_datasets.get_dataset(name, download=download)
    return _get_local_dataset(name, download, root)


def get_task(dataset_name: str, task_name: str, download: bool = False) -> BaseTask:
    """Drop-in for ``relbench.tasks.get_task`` that honours ``RDB2G_CACHE_DIR``."""
    root = get_cache_root()
    if root is None:
        return rb_tasks.get_task(dataset_name, task_name, download=download)
    return _get_local_task(dataset_name, task_name, download, root)


def _fetch(source: pooch.Pooch, root: Path, file_name: str) -> None:
    # Same files and checksums as RelBench's own registry, stored under <root>/relbench.
    registry = pooch.create(path=root / "relbench", base_url=source.base_url, registry=source.registry)
    registry.fetch(file_name, processor=pooch.Unzip(extract_dir="."), progressbar=True)


@lru_cache(maxsize=None)
def _get_local_dataset(name: str, download: bool, root: Path) -> Dataset:
    if download:
        _fetch(rb_datasets.DOWNLOAD_REGISTRY, root, f"{name}/db.zip")
    cls, args, kwargs = rb_datasets.dataset_registry[name]
    return cls(*args, **{**kwargs, "cache_dir": str(root / "relbench" / name)})


@lru_cache(maxsize=None)
def _get_local_task(dataset_name: str, task_name: str, download: bool, root: Path) -> BaseTask:
    if download:
        _fetch(rb_tasks.DOWNLOAD_REGISTRY, root, f"{dataset_name}/tasks/{task_name}.zip")
    dataset = _get_local_dataset(dataset_name, False, root)
    cls, args, kwargs = rb_tasks.task_registry[dataset_name][task_name]
    cache_dir = str(root / "relbench" / dataset_name / "tasks" / task_name)
    return cls(dataset, *args, **{**kwargs, "cache_dir": cache_dir})
