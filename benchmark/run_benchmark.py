"""
Run CAO++ on the CEC2017 benchmark suite (F1-F29) and save results to CSV.

Usage
-----
    python -m benchmark.run_benchmark                     # defaults: dim=30
    python -m benchmark.run_benchmark --dim 10 --runs 15  # custom
"""

import argparse
import csv
import os
import time

import numpy as np

from cao import CAO_pp
from benchmark.cec2017 import load_cec2017, FUNC_NAMES

# ---------------------------------------------------------------------------
#  Defaults
# ---------------------------------------------------------------------------
DEFAULTS = {
    "dim": 30,
    "n_agents": 30,
    "max_iter": 500,
    "n_runs": 30,
    "lb": -100.0,
    "ub": 100.0,
}


def run(dim, n_agents, max_iter, n_runs, lb, ub, out_dir):
    """Execute the full benchmark and write CSVs to *out_dir*."""
    os.makedirs(out_dir, exist_ok=True)

    print("Loading CEC2017 functions...")
    cec_funcs = load_cec2017(dim=dim)
    print(f"Loaded 29 functions (dim={dim}).\n")

    results_csv = os.path.join(out_dir, f"cao_results_dim{dim}.csv")
    raw_csv = os.path.join(out_dir, f"cao_raw_runs_dim{dim}.csv")
    conv_csv = os.path.join(out_dir, f"cao_convergence_dim{dim}.csv")

    # Write headers
    with open(raw_csv, "w", newline="") as f:
        csv.writer(f).writerow(["Benchmark", "Run", "CAO++"])
    with open(conv_csv, "w", newline="") as f:
        csv.writer(f).writerow(["Function", "Iteration", "CAO++"])

    print("=" * 70)
    print(f"  CEC2017 F1-F29  |  CAO++")
    print(f"  Dim={dim} | Agents={n_agents} | MaxIter={max_iter} | Runs={n_runs}")
    print("=" * 70)

    results = {}
    t_start = time.time()
    total_tasks = 29 * n_runs
    done = 0

    for fid in range(1, 30):
        func = cec_funcs[fid]["func"]
        raw_vals = []
        curves = []

        for run_i in range(n_runs):
            seed = run_i * 13 + 3
            best_f, conv = CAO_pp(func, lb, ub, dim, n_agents, max_iter, seed)
            raw_vals.append(best_f)
            curves.append(conv)

            with open(raw_csv, "a", newline="") as f:
                csv.writer(f).writerow([
                    f"F{fid}: {FUNC_NAMES[fid]}", run_i + 1, f"{best_f:.6e}"
                ])

            done += 1
            pct = done / total_tasks * 100
            bar_len = 30
            filled = int(bar_len * done / total_tasks)
            bar = "\u2588" * filled + "\u2591" * (bar_len - filled)
            elapsed = time.time() - t_start
            print(
                f"\r  [{bar}] {pct:5.1f}%  F{fid:02d} run {run_i+1}/{n_runs}"
                f"  ({elapsed:.0f}s)",
                end="",
                flush=True,
            )

        results[fid] = {
            "best": np.min(raw_vals),
            "mean": np.mean(raw_vals),
            "std": np.std(raw_vals),
            "worst": np.max(raw_vals),
            "median": np.median(raw_vals),
        }

        # Average convergence
        avg_conv = np.mean(curves, axis=0)
        with open(conv_csv, "a", newline="") as f:
            w = csv.writer(f)
            for it in range(max_iter + 1):
                w.writerow([f"F{fid}", it, f"{avg_conv[it]:.6e}"])

    # Summary CSV
    with open(results_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Benchmark", "Best", "Mean", "Std", "Worst", "Median"])
        for fid in range(1, 30):
            r = results[fid]
            w.writerow([
                f"F{fid}: {FUNC_NAMES[fid]}",
                f"{r['best']:.6e}",
                f"{r['mean']:.6e}",
                f"{r['std']:.6e}",
                f"{r['worst']:.6e}",
                f"{r['median']:.6e}",
            ])

    elapsed = time.time() - t_start
    print(f"\n\n{'='*70}")
    print("  RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Benchmark':<30s} {'Best':>14s} {'Mean':>14s} {'Std':>14s}")
    print("  " + "\u2500" * 72)
    for fid in range(1, 30):
        r = results[fid]
        name = f"F{fid}: {FUNC_NAMES[fid]}"
        print(f"  {name:<30s} {r['best']:14.4e} {r['mean']:14.4e} {r['std']:14.4e}")

    print(f"\n{'='*70}")
    print(f"  Done!  Total time: {elapsed:.0f}s")
    print(f"  Results CSV:      {results_csv}")
    print(f"  Raw runs CSV:     {raw_csv}")
    print(f"  Convergence CSV:  {conv_csv}")
    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description="Run CAO++ on CEC2017 F1-F29 benchmarks."
    )
    parser.add_argument("--dim", type=int, default=DEFAULTS["dim"],
                        help="Problem dimensionality (default: 30)")
    parser.add_argument("--agents", type=int, default=DEFAULTS["n_agents"],
                        help="Population size (default: 30)")
    parser.add_argument("--iter", type=int, default=DEFAULTS["max_iter"],
                        help="Max iterations (default: 500)")
    parser.add_argument("--runs", type=int, default=DEFAULTS["n_runs"],
                        help="Independent runs per function (default: 30)")
    parser.add_argument("--out", type=str, default=None,
                        help="Output directory (default: results/)")
    args = parser.parse_args()

    if args.out is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out_dir = os.path.join(root, "results")
    else:
        out_dir = args.out

    run(
        dim=args.dim,
        n_agents=args.agents,
        max_iter=args.iter,
        n_runs=args.runs,
        lb=DEFAULTS["lb"],
        ub=DEFAULTS["ub"],
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
