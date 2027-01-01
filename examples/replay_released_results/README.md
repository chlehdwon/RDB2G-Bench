# Replay the released GraphSAGE result tables

This optional example checks the authors' published `rel-f1 / driver-top3 / GraphSAGE` result tables against an independent CSV aggregation, without training a model. It is not a paper-wide reproduction.

Requirements: Python 3.12, NumPy 2.3.5 and pandas 2.2.3 (tested). No Torch or GPU is needed. Run from the repository root:

```sh
git worktree add --detach ../rdb2g-replay-base b31db992c3cdc3d72b868cccc340e144e95bcf6d
python examples/replay_released_results/acquire_replay.py
python examples/replay_released_results/replay.py --source ../rdb2g-replay-base --out examples/replay_released_results/results/replay.json
```

The explicit acquisition step downloads the 15 public CSVs (~2 MB) from [the pinned authors' release](https://huggingface.co/datasets/kaistdata/RDB2G-Bench/tree/9811321756c8019e4ecc09d7b71cffc1952c4539/RDB2G-Bench/rel-f1/driver-top3/GraphSAGE). With an existing verified cache, omit acquisition; `replay.py` runs offline. To point at a different copy of that same cache, use `--cache`. The included receipt records exact source URLs, byte lengths, Git blob identities and SHA-256 digests. The cache and report are not tracked.

Expected: 10,830 rows, 722 graph configurations, 6,498 native-versus-independent scalar comparisons and another 6,498 reverse-order comparisons. An intentional single-value change in a temporary copy must be rejected by the digest check. The checked-in scripts use the original pinned data accessor, not the new optional maintenance patches.

The example reports raw released metric units and sample standard deviations. It does not re-evaluate predictions, reproduce training, or verify paper-wide scores.

AI assistance was used in drafting and testing this example.
