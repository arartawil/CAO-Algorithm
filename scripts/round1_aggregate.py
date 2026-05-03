"""
Round 1 — consolidated comparison: CAO vs 15 competitors.

Reads every `raw_runs.csv` under `experiments/.../<algo>/<func>/CSV Data/`
and writes one folder per setting under `Round1/` containing:

    summary.csv             best/mean/std/worst/median per (func, algo)
    wilcoxon_vs_CAO.csv     Wilcoxon rank-sum test, CAO vs each competitor
    friedman_ranks.csv      Friedman ranks across all functions
    friedman_ranks_stats.txt  chi2 + p-value of the omnibus test
    convergence/<func>.png  mean convergence curves, one per function
    boxplots/<func>.png     box plots of final fitness, one per function

Algorithm "CAOpp" in source folders is relabelled "CAO" in every output.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.join(HERE, "experiments")
OUT_ROOT = os.path.join(HERE, "Round1")

CAO_LABEL    = "CAO"            # display name in outputs
CAO_SRC_NAME = "CAOpp"          # folder name on disk

COMPETITORS = ["GA", "DE", "WOA", "GWO", "HHO", "EO", "SCA", "PSO", "TSA", "RUN",
               "jSO", "LSHADE", "LAOA", "FGO", "OOA"]
ALL_ALGOS = [CAO_LABEL] + COMPETITORS   # 16 in total


SETTINGS = [
    dict(name="CEC_2017_D10", src=os.path.join(EXP_ROOT, "CEC_2017_30_500"),
         pattern="{algo}_CEC2017_D10"),
    dict(name="CEC_2017_D30", src=os.path.join(EXP_ROOT, "CEC_2017_30_500"),
         pattern="{algo}_CEC2017_D30"),
    dict(name="CEC_2017_D50", src=os.path.join(EXP_ROOT, "CEC_2017_30_500"),
         pattern="{algo}_CEC2017_D50"),
    dict(name="CEC_2022_D20", src=os.path.join(EXP_ROOT, "CEC_2022_30_500"),
         pattern="{algo}_CEC2022_D20"),
    dict(name="Engineering_Penalty", src=os.path.join(EXP_ROOT, "Engineering_30_500"),
         pattern="{algo}"),
    dict(name="Engineering_EPS", src=os.path.join(EXP_ROOT, "Engineering_30_500_EPS"),
         pattern="{algo}"),
]


# ─── data loading ─────────────────────────────────────────────────────────

def load_setting(setting):
    """Return bests[func][algo] = ndarray, convs[func][algo] = ndarray."""
    bests, convs = {}, {}
    for label in ALL_ALGOS:
        src_name = CAO_SRC_NAME if label == CAO_LABEL else label
        algo_dir = os.path.join(setting["src"], setting["pattern"].format(algo=src_name))
        if not os.path.isdir(algo_dir):
            continue
        for func_name in sorted(os.listdir(algo_dir)):
            csv_path = os.path.join(algo_dir, func_name, "CSV Data", "raw_runs.csv")
            if not os.path.isfile(csv_path):
                continue
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue
            if len(df) == 0:
                continue
            bests.setdefault(func_name, {})[label] = df["BestFitness"].astype(float).values
            conv_cols = [c for c in df.columns if c.startswith("Conv_")]
            if conv_cols:
                convs.setdefault(func_name, {})[label] = df[conv_cols].mean(axis=0).values
    return bests, convs


# ─── tables ───────────────────────────────────────────────────────────────

def write_summary_csv(bests, path):
    rows = []
    for func in sorted(bests.keys()):
        for algo in ALL_ALGOS:
            arr = bests[func].get(algo)
            if arr is None or len(arr) == 0:
                continue
            rows.append({
                "Function":  func,
                "Algorithm": algo,
                "Best":      float(np.min(arr)),
                "Mean":      float(np.mean(arr)),
                "Std":       float(np.std(arr)),
                "Median":    float(np.median(arr)),
                "Worst":     float(np.max(arr)),
            })
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6e")


def write_wilcoxon_csv(bests, path):
    rows = []
    for func in sorted(bests.keys()):
        cao = bests[func].get(CAO_LABEL)
        if cao is None or len(cao) < 2:
            continue
        for algo in COMPETITORS:
            comp = bests[func].get(algo)
            if comp is None or len(comp) < 2:
                rows.append({"Function": func, "Competitor": algo,
                             "p_value": np.nan, "Result": "N/A"})
                continue
            try:
                _, p = stats.ranksums(cao, comp)
            except Exception:
                p = np.nan
            if np.isnan(p):
                result = "N/A"
            elif p < 0.05:
                result = "+" if np.median(cao) < np.median(comp) else "-"
            else:
                result = "="
            rows.append({"Function": func, "Competitor": algo,
                         "p_value": p, "Result": result})
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6e")


def write_friedman_csv(bests, path):
    funcs_used, matrix = [], []
    for func in sorted(bests.keys()):
        row = []
        complete = True
        for algo in ALL_ALGOS:
            arr = bests[func].get(algo)
            if arr is None or len(arr) == 0:
                complete = False
                break
            row.append(np.mean(arr))
        if complete:
            funcs_used.append(func)
            matrix.append(row)
    if not matrix:
        return
    M = np.asarray(matrix)
    ranks = np.zeros_like(M)
    for i in range(M.shape[0]):
        ranks[i] = stats.rankdata(M[i])  # lower fitness => lower rank
    mean_ranks = ranks.mean(axis=0)
    try:
        chi2, p = stats.friedmanchisquare(*M.T)
    except Exception:
        chi2, p = np.nan, np.nan

    df = pd.DataFrame({"Algorithm": ALL_ALGOS, "Mean_Rank": mean_ranks})
    df["Final_Rank"] = stats.rankdata(df["Mean_Rank"])
    df = df.sort_values("Mean_Rank").reset_index(drop=True)
    df.to_csv(path, index=False, float_format="%.4f")
    with open(path.replace(".csv", "_stats.txt"), "w") as f:
        f.write(f"Friedman test\n")
        f.write(f"chi2     = {chi2}\n")
        f.write(f"p-value  = {p}\n")
        f.write(f"#funcs   = {len(matrix)} (only those complete across all algos)\n")
        f.write(f"#algos   = {len(ALL_ALGOS)}\n")


# ─── plots ────────────────────────────────────────────────────────────────

def _safe_filename(name):
    return (name.replace(" ", "_").replace("(", "").replace(")", "")
                .replace(",", "").replace("/", "_"))


def _set_log_if_safe(values):
    """Use log y-axis only if all data > 0."""
    flat = np.concatenate([np.asarray(v).ravel() for v in values])
    if np.all(flat > 0):
        plt.yscale("log")


def plot_convergence(convs, func, path):
    if func not in convs:
        return
    plt.figure(figsize=(8, 5))
    arrays_for_scale = []
    for algo in ALL_ALGOS:
        c = convs[func].get(algo)
        if c is None:
            continue
        is_cao = (algo == CAO_LABEL)
        plt.plot(c, label=algo,
                 linewidth=2.0 if is_cao else 1.0,
                 color="black" if is_cao else None,
                 zorder=10 if is_cao else 1)
        arrays_for_scale.append(c)
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness (mean over 30 runs)")
    plt.title(f"Convergence: {func}")
    if arrays_for_scale:
        _set_log_if_safe(arrays_for_scale)
    plt.legend(fontsize=7, ncol=2, loc="best")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_boxplot(bests, func, path):
    if func not in bests:
        return
    data, labels = [], []
    for algo in ALL_ALGOS:
        arr = bests[func].get(algo)
        if arr is None:
            continue
        data.append(arr)
        labels.append(algo)
    if not data:
        return
    plt.figure(figsize=(10, 5))
    plt.boxplot(data, labels=labels)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Best Fitness")
    plt.title(f"Box plot: {func}")
    _set_log_if_safe(data)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# ─── orchestration ────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    overall_summary = {}
    for setting in SETTINGS:
        print(f"\n=== {setting['name']} ===")
        if not os.path.isdir(setting["src"]):
            print(f"  [skip] {setting['src']} not found")
            continue
        out_dir = os.path.join(OUT_ROOT, setting["name"])
        os.makedirs(os.path.join(out_dir, "convergence"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "boxplots"), exist_ok=True)

        bests, convs = load_setting(setting)
        if not bests:
            print(f"  [warn] no data found for {setting['name']}")
            continue

        write_summary_csv (bests, os.path.join(out_dir, "summary.csv"))
        write_wilcoxon_csv(bests, os.path.join(out_dir, "wilcoxon_vs_CAO.csv"))
        write_friedman_csv(bests, os.path.join(out_dir, "friedman_ranks.csv"))

        for func in sorted(bests.keys()):
            safe = _safe_filename(func)
            plot_convergence(convs, func, os.path.join(out_dir, "convergence", f"{safe}.png"))
            plot_boxplot(bests, func, os.path.join(out_dir, "boxplots", f"{safe}.png"))

        n_funcs = len(bests)
        n_algos = len({a for f in bests for a in bests[f]})
        overall_summary[setting["name"]] = (n_funcs, n_algos)
        print(f"  -> {n_funcs} functions, {n_algos} algorithms, plots & CSVs written")

    print(f"\nDone. Output: {OUT_ROOT}")
    print("Summary:")
    for k, (nf, na) in overall_summary.items():
        print(f"  {k:24s}  {nf:>3} funcs  {na:>2} algos")


if __name__ == "__main__":
    main()
