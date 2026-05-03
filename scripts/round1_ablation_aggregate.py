"""
Build Round1/Ablation/ — consolidated CAO ablation study.

For the seven variants under `experiments/CEC_2017_30_500_ABLATION/` produces:

    summary.csv             best/mean/std per (function, variant)
    wilcoxon_vs_Full.csv    significance of each knock-out vs the Full algorithm
    friedman_ranks.csv      mean rank per variant across the 29 functions
    friedman_ranks_stats.txt
    impact_summary.csv      per-mechanism: how much CAO suffers when it's removed
    convergence/<func>.png  all 7 variants on one convergence chart
    boxplots/<func>.png     all 7 variants on one box plot

The variant `CAOpp_Full` is relabelled **CAO** in every output, matching
the naming used in the rest of Round1.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE     = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.join(HERE, "experiments", "CEC_2017_30_500_ABLATION")
OUT_ROOT = os.path.join(HERE, "Round1", "Ablation")

# Source folder name -> display label
VARIANTS = [
    ("CAOpp_Full",        "CAO"),
    ("CAOpp_NoChaotic",   "CAO-NoChaotic"),
    ("CAOpp_NoOBL",       "CAO-NoOBL"),
    ("CAOpp_NoLevy",      "CAO-NoLevy"),
    ("CAOpp_NoElite",     "CAO-NoElite"),
    ("CAOpp_NoRestart",   "CAO-NoRestart"),
    ("CAOpp_NoAutophagy", "CAO-NoAutophagy"),
]
LABELS = [lbl for _, lbl in VARIANTS]
FULL   = "CAO"
KNOCK  = [l for l in LABELS if l != FULL]


def load_all():
    """Return bests[func][label] and convs[func][label]."""
    bests, convs = {}, {}
    for src_name, label in VARIANTS:
        algo_dir = os.path.join(EXP_ROOT, f"{src_name}_CEC2017_D30")
        if not os.path.isdir(algo_dir):
            print(f"  [skip] {algo_dir}")
            continue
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
            bests.setdefault(func, {})[label] = df["BestFitness"].astype(float).values
            cc = [c for c in df.columns if c.startswith("Conv_")]
            if cc:
                convs.setdefault(func, {})[label] = df[cc].mean(axis=0).values
    return bests, convs


def write_summary(bests, path):
    rows = []
    for func in sorted(bests.keys()):
        for label in LABELS:
            arr = bests[func].get(label)
            if arr is None or len(arr) == 0:
                continue
            rows.append({
                "Function":  func,
                "Variant":   label,
                "Best":      float(np.min(arr)),
                "Mean":      float(np.mean(arr)),
                "Std":       float(np.std(arr)),
                "Median":    float(np.median(arr)),
                "Worst":     float(np.max(arr)),
            })
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6e")


def write_wilcoxon_vs_full(bests, path):
    rows = []
    for func in sorted(bests.keys()):
        full = bests[func].get(FULL)
        if full is None or len(full) < 2:
            continue
        for k in KNOCK:
            arr = bests[func].get(k)
            if arr is None or len(arr) < 2:
                rows.append({"Function": func, "Knockout": k,
                             "p_value": np.nan, "Result": "N/A"})
                continue
            try:
                _, p = stats.ranksums(full, arr)
            except Exception:
                p = np.nan
            if np.isnan(p):
                result = "N/A"
            elif p < 0.05:
                # "+" = full is significantly better → mechanism MATTERS
                result = "+" if np.median(full) < np.median(arr) else "-"
            else:
                result = "="
            rows.append({"Function": func, "Knockout": k,
                         "p_value": p, "Result": result})
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6e")


def write_friedman(bests, path):
    funcs_used, M = [], []
    for func in sorted(bests.keys()):
        row, ok = [], True
        for label in LABELS:
            arr = bests[func].get(label)
            if arr is None or len(arr) == 0:
                ok = False
                break
            row.append(np.mean(arr))
        if ok:
            funcs_used.append(func)
            M.append(row)
    if not M:
        return
    M = np.asarray(M)
    ranks = np.zeros_like(M)
    for i in range(M.shape[0]):
        ranks[i] = stats.rankdata(M[i])
    mean_ranks = ranks.mean(axis=0)
    try:
        chi2, p = stats.friedmanchisquare(*M.T)
    except Exception:
        chi2, p = np.nan, np.nan

    df = pd.DataFrame({"Variant": LABELS, "Mean_Rank": mean_ranks})
    df["Final_Rank"] = stats.rankdata(df["Mean_Rank"])
    df = df.sort_values("Mean_Rank").reset_index(drop=True)
    df.to_csv(path, index=False, float_format="%.4f")
    with open(path.replace(".csv", "_stats.txt"), "w") as f:
        f.write(f"Friedman test on CAO ablation\n")
        f.write(f"chi2     = {chi2}\n")
        f.write(f"p-value  = {p}\n")
        f.write(f"#funcs   = {len(M)}\n")
        f.write(f"#variants= {len(LABELS)}\n")


def write_impact_summary(bests, path):
    """For each knock-out, count how many functions where Full beats / loses to it."""
    rows = []
    for k in KNOCK:
        wins = ties = losses = 0
        for func in sorted(bests.keys()):
            full = bests[func].get(FULL)
            arr  = bests[func].get(k)
            if full is None or arr is None or len(full) < 2 or len(arr) < 2:
                continue
            try:
                _, p = stats.ranksums(full, arr)
            except Exception:
                continue
            if np.isnan(p) or p >= 0.05:
                ties += 1
            elif np.median(full) < np.median(arr):
                wins += 1   # removing this mechanism HURT (Full is better)
            else:
                losses += 1  # removing it actually helped (rare)
        rows.append({
            "Mechanism_removed":   k.replace("CAO-No", ""),
            "Functions_where_Full_wins":   wins,
            "Functions_where_no_difference": ties,
            "Functions_where_knockout_wins": losses,
            "Total_functions": wins + ties + losses,
        })
    df = pd.DataFrame(rows).sort_values("Functions_where_Full_wins", ascending=False)
    df.to_csv(path, index=False)


def _set_log_if_safe(arrays):
    flat = np.concatenate([np.asarray(a).ravel() for a in arrays])
    if np.all(flat > 0):
        plt.yscale("log")


def plot_convergence(convs, func, path):
    if func not in convs:
        return
    plt.figure(figsize=(8, 5))
    arrs = []
    for label in LABELS:
        c = convs[func].get(label)
        if c is None:
            continue
        is_full = (label == FULL)
        plt.plot(c, label=label,
                 linewidth=2.0 if is_full else 1.0,
                 color="black" if is_full else None,
                 zorder=10 if is_full else 1)
        arrs.append(c)
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness (mean over 30 runs)")
    plt.title(f"Ablation Convergence: {func}")
    if arrs:
        _set_log_if_safe(arrs)
    plt.legend(fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_boxplot(bests, func, path):
    if func not in bests:
        return
    data, lbls = [], []
    for label in LABELS:
        arr = bests[func].get(label)
        if arr is None:
            continue
        data.append(arr)
        lbls.append(label)
    if not data:
        return
    plt.figure(figsize=(9, 5))
    plt.boxplot(data, labels=lbls)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Best Fitness")
    plt.title(f"Ablation: {func}")
    _set_log_if_safe(data)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "convergence"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "boxplots"), exist_ok=True)

    print("Loading ablation data...")
    bests, convs = load_all()
    if not bests:
        print("No ablation data found.")
        return

    print("Writing tables...")
    write_summary       (bests, os.path.join(OUT_ROOT, "summary.csv"))
    write_wilcoxon_vs_full(bests, os.path.join(OUT_ROOT, "wilcoxon_vs_Full.csv"))
    write_friedman      (bests, os.path.join(OUT_ROOT, "friedman_ranks.csv"))
    write_impact_summary(bests, os.path.join(OUT_ROOT, "impact_summary.csv"))

    print("Writing plots...")
    for func in sorted(bests.keys()):
        safe = func.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
        plot_convergence(convs, func, os.path.join(OUT_ROOT, "convergence", f"{safe}.png"))
        plot_boxplot   (bests, func, os.path.join(OUT_ROOT, "boxplots",    f"{safe}.png"))

    n_funcs = len(bests)
    n_vars  = len({v for f in bests for v in bests[f]})
    print(f"\nDone. {n_funcs} functions, {n_vars} variants.")
    print(f"Output: {OUT_ROOT}")


if __name__ == "__main__":
    main()
