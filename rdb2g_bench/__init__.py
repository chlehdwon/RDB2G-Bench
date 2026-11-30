__version__ = "0.1.0"
__author__ = "Dongwon Choi"
__email__ = "chlehdwon@kaist.ac.kr"

import os as _os
import sys as _sys
import warnings as _warnings

# Opt-in local cache (see rdb2g_bench/common/cache.py). huggingface_hub and hf_xet read their
# cache locations from the environment only once, so these must be set before they are imported.
if _os.environ.get("RDB2G_CACHE_DIR"):
    _hf_root = _os.path.join(_os.path.realpath(_os.path.expanduser(_os.environ["RDB2G_CACHE_DIR"])), "huggingface")
    for _var, _sub in (("HF_HUB_CACHE", "hub"), ("HF_XET_CACHE", "xet"), ("HF_DATASETS_CACHE", "datasets")):
        _os.environ.setdefault(_var, _os.path.join(_hf_root, _sub))
    if "huggingface_hub" in _sys.modules:
        _warnings.warn(
            "RDB2G_CACHE_DIR is set, but huggingface_hub was imported before rdb2g_bench, so some "
            "Hugging Face files may still go to its default cache. Import rdb2g_bench first."
        )

# Import main modules for easy access
from . import benchmark
from . import common
from . import dataset

__all__ = [
    "__version__",
    "__author__", 
    "__email__",
    "benchmark",
    "common", 
    "dataset",
] 