"""
Truncate the CEC 2022 D=20 results from the old (1000-iter) folder
into 500-iter equivalents, then drop them into the project's
`experiments/CEC_2022_30_500/` so they line up with the runs we did
at 500 iterations.

For each (algo, function):
  - read old `raw_runs.csv`     (1001 conv columns: Conv_0 .. Conv_1000)
  - new BestFitness  := Conv_500      (deterministic given the same seed)
  - new conv columns := Conv_0..Conv_500
  - rewrite raw_runs.csv, results.csv, convergence.csv

SOA is skipped per request. OOA is skipped because the project already
has its own OOA result at 500 iters.
"""

import os
import shutil
import numpy as np
import pandas as pd

SRC_ROOT = "c:/Users/ROG SRTIX/Desktop/pkg/all the result i have/experiments/CEC_2022_30_1000"
DST_ROOT = "c:/Users/ROG SRTIX/Desktop/pkg/CAO/experiments/CEC_2022_30_500"
KEEP_ITERS = 500   # truncate to Conv_0..Conv_500 inclusive

# Algos we want from old folder. Skip:
#   - SOA  (per user request)
#   - OOA  (already runs at 500 iters in this project)
ALGOS_TO_COPY = [
    "BRO", "CCOA", "DE", "EO", "GA", "GOA", "GWO", "HHO",
    "PSO", "RIME", "SBOA", "SCA", "SGO", "WOA",
]


def truncate_one(algo_name, src_algo_dir, dst_algo_dir):
    """Truncate every function under one algo's directory."""
    if not os.path.isdir(src_algo_dir):
        print(f"  [skip] not found: {src_algo_dir}")
        return 0
    n_funcs = 0
    for fname in sorted(os.listdir(src_algo_dir)):
        src_func = os.path.join(src_algo_dir, fname)
        if not os.path.isdir(src_func):
            continue
        src_csv_dir = os.path.join(src_func, "CSV Data")
        if not os.path.isdir(src_csv_dir):
            continue

        dst_func = os.path.join(dst_algo_dir, fname)
        dst_csv_dir = os.path.join(dst_func, "CSV Data")
        os.makedirs(dst_csv_dir, exist_ok=True)

        # ── raw_runs.csv ──────────────────────────────────────────────
        try:
            df = pd.read_csv(os.path.join(src_csv_dir, "raw_runs.csv"))
        except Exception as e:
            print(f"    [skip] {fname}: cannot read raw_runs.csv ({e})")
            continue
        if len(df) == 0:
            print(f"    [skip] {fname}: raw_runs.csv is empty")
            continue
        meta_cols = ["Benchmark", "Algorithm", "Run", "BestFitness", "Time_s"]
        conv_cols_keep = [f"Conv_{i}" for i in range(KEEP_ITERS + 1)]
        missing = [c for c in conv_cols_keep if c not in df.columns]
        if missing:
            print(f"    [skip] {fname}: missing {len(missing)} convergence columns (e.g. {missing[0]})")
            continue
        df_new = df[meta_cols + conv_cols_keep].copy()
        df_new["BestFitness"] = df_new[f"Conv_{KEEP_ITERS}"]
        df_new.to_csv(os.path.join(dst_csv_dir, "raw_runs.csv"), index=False)

        # ── results.csv (recompute summary over the truncated bests) ─
        bests = df_new["BestFitness"].values
        results_row = {
            "Benchmark": df_new["Benchmark"].iloc[0],
            "Algorithm": algo_name,
            "Mean":   f"{np.mean(bests):.6e}",
            "Std":    f"{np.std(bests):.6e}",
            "Best":   f"{np.min(bests):.6e}",
            "Worst":  f"{np.max(bests):.6e}",
            "Median": f"{np.median(bests):.6e}",
        }
        pd.DataFrame([results_row]).to_csv(
            os.path.join(dst_csv_dir, "results.csv"), index=False
        )

        # ── convergence.csv (mean conv over runs, truncated) ─────────
        iter_cols = [f"Iter_{i}" for i in range(KEEP_ITERS + 1)]
        mean_conv = df_new[conv_cols_keep].mean(axis=0).values
        conv_row = {"Benchmark": df_new["Benchmark"].iloc[0], "Algorithm": algo_name}
        for col, val in zip(iter_cols, mean_conv):
            conv_row[col] = f"{val:.6e}"
        pd.DataFrame([conv_row]).to_csv(
            os.path.join(dst_csv_dir, "convergence.csv"), index=False
        )

        n_funcs += 1
    return n_funcs


if __name__ == "__main__":
    os.makedirs(DST_ROOT, exist_ok=True)
    grand_total = 0
    for algo in ALGOS_TO_COPY:
        src = os.path.join(SRC_ROOT, f"{algo}_CEC2022_D20")
        dst = os.path.join(DST_ROOT, f"{algo}_CEC2022_D20")
        n = truncate_one(algo, src, dst)
        print(f"{algo:>5}  ->  {n} function folders rewritten")
        grand_total += n
    print(f"\nDone. {grand_total} function folders truncated to {KEEP_ITERS} iters.")
