"""
Build Round1/Param_Sensitivity/ — consolidated CAO parameter-sensitivity study.

For the 24 sweep variants under `experiments/CEC_2017_30_500_PARAM_SENS/`,
each varying one of six hyperparameters across four values:

    summary.csv               best/mean/std per (function, parameter, value)
    sensitivity_summary.csv   per parameter: best value, range of mean ranks,
                              "sensitivity" = how much the rank changes
    per_param/<param>_ranks.csv  table of values × functions, ranked
    plots/<param>_meanrank.png   mean Friedman rank vs parameter value
    plots/<param>_perfunc.png    mean fitness per value, one curve per func
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE     = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.join(HERE, "experiments", "CEC_2017_30_500_PARAM_SENS")
OUT_ROOT = os.path.join(HERE, "Round1", "Param_Sensitivity")

# Sweep grid — must match cao_param_sweep/cao_sweep.py
SWEEP = {
    "sigma_max":    [0.5, 0.7, 0.9, 1.1],
    "lam":          [1.5, 3.5, 5.5, 7.5],
    "p_dmax":       [0.70, 0.85, 0.92, 0.99],
    "elite_frac":   [0.10, 0.20, 0.33, 0.50],
    "obl_interval": [10, 20, 40, 80],
    "worst_frac":   [0.10, 0.20, 0.33, 0.50],
}
DEFAULTS = {
    "sigma_max": 0.9, "lam": 3.5, "p_dmax": 0.92,
    "elite_frac": 0.20, "obl_interval": 20, "worst_frac": 0.20,
}


def _fmt_value(v):
    """Reproduce the folder-name encoding used at sweep generation."""
    return str(v).replace(".", "p")


def folder_for(param, value):
    return f"CAOpp_{param}_{_fmt_value(value)}_CEC2017_D30"


def load_one(param, value):
    """Return bests[func] = ndarray over 30 runs."""
    algo_dir = os.path.join(EXP_ROOT, folder_for(param, value))
    if not os.path.isdir(algo_dir):
        return {}
    bests = {}
    for func in sorted(os.listdir(algo_dir)):
        csv = os.path.join(algo_dir, func, "CSV Data", "raw_runs.csv")
        if not os.path.isfile(csv):
            continue
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        if len(df) == 0:
            continue
        bests[func] = df["BestFitness"].astype(float).values
    return bests


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "per_param"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "plots"),     exist_ok=True)

    # ── Load everything ──
    print("Loading data...")
    data = {}    # data[param][value][func] = ndarray
    for param, values in SWEEP.items():
        data[param] = {}
        for v in values:
            data[param][v] = load_one(param, v)
            n = len(data[param][v])
            print(f"  {param}={v:>5}: {n} functions")

    # ── Long-format summary.csv ──
    print("\nWriting summary.csv...")
    rows = []
    for param, vals in data.items():
        for v, fmap in vals.items():
            for func, arr in fmap.items():
                rows.append({
                    "Parameter": param,
                    "Value":     v,
                    "Function":  func,
                    "Best":      float(np.min(arr)),
                    "Mean":      float(np.mean(arr)),
                    "Std":       float(np.std(arr)),
                    "Median":    float(np.median(arr)),
                    "Worst":     float(np.max(arr)),
                })
    pd.DataFrame(rows).to_csv(
        os.path.join(OUT_ROOT, "summary.csv"), index=False, float_format="%.6e"
    )

    # ── Per-parameter analysis ──
    print("Writing per-param tables and plots...")
    sens_rows = []
    for param, vals in data.items():
        # Build matrix: rows = functions, cols = values; entries = mean fitness
        all_funcs = sorted(set().union(*[set(v.keys()) for v in vals.values()]))
        mat_rows = []
        for func in all_funcs:
            row = []
            ok = True
            for v in SWEEP[param]:
                arr = vals.get(v, {}).get(func)
                if arr is None or len(arr) == 0:
                    ok = False
                    break
                row.append(np.mean(arr))
            if ok:
                mat_rows.append((func, row))
        if not mat_rows:
            continue
        funcs = [r[0] for r in mat_rows]
        M = np.array([r[1] for r in mat_rows])

        # Per-row ranks (lower mean = better = lower rank)
        ranks = np.zeros_like(M)
        for i in range(M.shape[0]):
            ranks[i] = stats.rankdata(M[i])
        mean_ranks = ranks.mean(axis=0)

        # Save the per-parameter table
        cols = [f"{param}={v}" for v in SWEEP[param]]
        df_param = pd.DataFrame(M, index=funcs, columns=cols)
        df_param.loc["MEAN_RANK"] = mean_ranks
        df_param.to_csv(os.path.join(OUT_ROOT, "per_param", f"{param}_ranks.csv"),
                        float_format="%.6e")

        # ── Mean-rank vs value plot ──
        plt.figure(figsize=(6.5, 4))
        plt.plot(SWEEP[param], mean_ranks, marker="o", linewidth=2, color="#1f77b4")
        # Highlight the default value
        if param in DEFAULTS:
            d = DEFAULTS[param]
            if d in SWEEP[param]:
                idx = SWEEP[param].index(d)
                plt.plot(d, mean_ranks[idx], marker="s", markersize=14,
                         markerfacecolor="none", markeredgecolor="red",
                         markeredgewidth=2, label="default")
                plt.legend()
        plt.xlabel(f"{param}")
        plt.ylabel("Mean Friedman rank (lower = better)")
        plt.title(f"Sensitivity: {param}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_ROOT, "plots", f"{param}_meanrank.png"), dpi=130)
        plt.close()

        # ── Per-function curves plot ──
        plt.figure(figsize=(7, 5))
        for i, func in enumerate(funcs):
            short = func.replace("CEC17_", "").split("_")[0]
            plt.plot(SWEEP[param], M[i], marker=".", linewidth=1.0, label=short, alpha=0.9)
        plt.xlabel(f"{param}")
        plt.ylabel("Mean best fitness")
        plt.title(f"{param} sweep — per-function mean fitness")
        if np.all(M > 0):
            plt.yscale("log")
        plt.legend(fontsize=7, ncol=2)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_ROOT, "plots", f"{param}_perfunc.png"), dpi=130)
        plt.close()

        # ── Sensitivity summary row ──
        best_val = SWEEP[param][int(np.argmin(mean_ranks))]
        rank_range = float(mean_ranks.max() - mean_ranks.min())
        sens_rows.append({
            "Parameter":      param,
            "Default":        DEFAULTS.get(param),
            "Values_swept":   ";".join(str(v) for v in SWEEP[param]),
            "Best_value":     best_val,
            "Best_mean_rank": float(mean_ranks.min()),
            "Worst_mean_rank": float(mean_ranks.max()),
            "Rank_spread":    rank_range,
            "Sensitivity":    "high" if rank_range >= 1.5
                              else "medium" if rank_range >= 0.7 else "low",
        })

    # ── Sensitivity summary CSV ──
    sens_df = pd.DataFrame(sens_rows).sort_values("Rank_spread", ascending=False)
    sens_df.to_csv(os.path.join(OUT_ROOT, "sensitivity_summary.csv"),
                   index=False, float_format="%.4f")

    print(f"\nDone. Output: {OUT_ROOT}")


if __name__ == "__main__":
    main()
