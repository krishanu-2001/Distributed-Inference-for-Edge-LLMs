"""Measure how many cache hits each run lost to eviction.

Replays every run in processing order against an unbounded radix tree per node
(nothing is ever evicted) and compares that ideal hit count with the hits the
backend actually reported. Rates are weighted by prompt tokens.

    python -m src.evict_check runs/tacc/job_X/run_A runs/tacc/job_Y/run_B ... [--out file.csv]

results.csv stores only the tail of each prompt, so full prompts are rebuilt
from the run's request file (config.yaml -> requests) by request_id.
"""

import argparse

import pandas as pd

from src.config import load_config
from src.radix_tree import RadixTree
from src.request_loader import load_requests
from src.router import mock_tokenize


def check(run_dir: str) -> dict:
    df = pd.read_csv(f"{run_dir}/results.csv", sep="|").sort_values("request_id")
    cfg = load_config(f"{run_dir}/config.yaml")
    src = load_requests(cfg.requests, cfg.cluster.num_nodes, 0).reset_index(drop=True)
    if len(src) != len(df):
        raise ValueError(f"{run_dir}: {len(df)} results but {len(src)} requests (run used --limit?)")
    df["text"] = src.loc[df["request_id"], "text"].values
    df = df[df["error"].isna()]

    trees: dict[int, RadixTree] = {}
    ideal = []
    for text, node in zip(df["text"], df["processed_by"]):
        ids = mock_tokenize(text)
        tree = trees.setdefault(node, RadixTree())
        matched, _ = tree.match_prefix(ids, touch=False)
        ideal.append(min(matched, len(ids)))
        tree.insert(ids)
    df["ideal"] = ideal

    total = df["input_tokens"].sum()
    actual = df["cache_hit_tokens"].clip(upper=df["input_tokens"])
    lost = (df["ideal"] - actual).clip(lower=0)
    with open(f"{run_dir}/run.log") as f:
        sim_evictions = sum("evicted" in line for line in f)
    return {
        "run": run_dir.rstrip("/").split("/")[-1],
        "policy": cfg.router.policy,
        "kv_cap_tokens": cfg.node.max_tokens,
        "requests": len(df),
        "uncapped_hit_pct": round(100 * df["ideal"].sum() / total, 1),
        "actual_hit_pct": round(100 * actual.sum() / total, 1),
        "lost_to_eviction_pts": round(100 * lost.sum() / total, 1),
        "requests_hurt_pct": round(100 * (lost > 16).mean(), 1),
        "sim_eviction_events": sim_evictions,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--out", help="also write the table as CSV")
    args = p.parse_args()
    table = pd.DataFrame([check(d) for d in args.run_dirs])
    print(table.to_string(index=False))
    if args.out:
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
