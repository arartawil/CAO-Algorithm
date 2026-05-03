"""
Build Round1/Engineering_Selected/ — focused engineering comparison
covering the three problems chosen for the paper:

    1. Welded_Beam        (kept by request)
    2. Speed_Reducer      (CAO ranks #1 in both penalty and ε-constrained)
    3. Spring             (CAO ranks #1 in ε-constrained)

For each problem and each constraint-handling method (penalty / EPS):
  - mean / std / best / worst per algorithm in `summary.csv`
  - Wilcoxon CAO-vs-each-competitor in `wilcoxon_vs_CAO.csv`
  - per-problem convergence and box plots
"""

import os
import shutil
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
OUT_ROOT = os.path.join(HERE, "Round1", "Engineering_Selected")

CAO_LABEL    = "CAO"
CAO_SRC_NAME = "CAOpp"

ALL_ALGOS = [CAO_LABEL, "GA", "DE", "WOA", "GWO", "HHO", "EO", "SCA", "PSO",
             "TSA", "RUN", "jSO", "LSHADE", "LAOA", "FGO", "OOA"]
COMPETITORS = [a for a in ALL_ALGOS if a != CAO_LABEL]

PROBLEMS = ["Welded_Beam", "Speed_Reducer", "Spring"]

METHODS = [
    ("Penalty", os.path.join(EXP_ROOT, "Engineering_30_500")),
    ("EPS",     os.path.join(EXP_ROOT, "Engineering_30_500_EPS")),
]


def load_problem(method_root, problem):
    """Return bests[algo] = ndarray of best fitness, convs[algo] = mean conv."""
    bests, convs = {}, {}
    for label in ALL_ALGOS:
        src_name = CAO_SRC_NAME if label == CAO_LABEL else label
        csv_path = os.path.join(method_root, src_name, problem, "CSV Data", "raw_runs.csv")
        if not os.path.isfile(csv_path):
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if len(df) == 0:
            continue
        bests[label] = df["BestFitness"].astype(float).values
        conv_cols = [c for c in df.columns if c.startswith("Conv_")]
        if conv_cols:
            convs[label] = df[conv_cols].mean(axis=0).values
    return bests, convs


def write_summary(bests, out_path, method, problem):
    rows = []
    for algo in ALL_ALGOS:
        arr = bests.get(algo)
        if arr is None or len(arr) == 0:
            continue
        rows.append({
            "Problem":   problem,
            "Method":    method,
            "Algorithm": algo,
            "Best":      float(np.min(arr)),
            "Mean":      float(np.mean(arr)),
            "Std":       float(np.std(arr)),
            "Median":    float(np.median(arr)),
            "Worst":     float(np.max(arr)),
        })
    pd.DataFrame(rows).to_csv(out_path, index=False, float_format="%.6e")


def write_wilcoxon(bests, out_path, problem, method):
    rows = []
    cao = bests.get(CAO_LABEL)
    if cao is None or len(cao) < 2:
        return
    for algo in COMPETITORS:
        comp = bests.get(algo)
        if comp is None or len(comp) < 2:
            rows.append({"Problem": problem, "Method": method, "Competitor": algo,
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
        rows.append({"Problem": problem, "Method": method, "Competitor": algo,
                     "p_value": p, "Result": result})
    pd.DataFrame(rows).to_csv(out_path, index=False, float_format="%.6e")


def plot_convergence(convs, problem, method, out_path):
    if not convs:
        return
    plt.figure(figsize=(8, 5))
    for algo in ALL_ALGOS:
        c = convs.get(algo)
        if c is None:
            continue
        is_cao = (algo == CAO_LABEL)
        plt.plot(c, label=algo,
                 linewidth=2.0 if is_cao else 1.0,
                 color="black" if is_cao else None,
                 zorder=10 if is_cao else 1)
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness (mean over 30 runs)")
    plt.title(f"{problem} ({method}) — Convergence")
    flat = np.concatenate([c.ravel() for c in convs.values()])
    if np.all(flat > 0):
        plt.yscale("log")
    plt.legend(fontsize=7, ncol=2, loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_boxplot(bests, problem, method, out_path):
    if not bests:
        return
    data, labels = [], []
    for algo in ALL_ALGOS:
        arr = bests.get(algo)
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
    plt.title(f"{problem} ({method}) — Box plot")
    flat = np.concatenate([np.asarray(d).ravel() for d in data])
    if np.all(flat > 0):
        plt.yscale("log")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def copy_raw_data(method_root, method, problem, dst_root):
    """Copy each algo's CSV folder for this problem to a single tree."""
    for label in ALL_ALGOS:
        src_name = CAO_SRC_NAME if label == CAO_LABEL else label
        src_dir = os.path.join(method_root, src_name, problem, "CSV Data")
        if not os.path.isdir(src_dir):
            continue
        dst_dir = os.path.join(dst_root, problem, method, label)
        os.makedirs(dst_dir, exist_ok=True)
        for fname in os.listdir(src_dir):
            shutil.copy2(os.path.join(src_dir, fname),
                         os.path.join(dst_dir, fname))


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    aggregate_summary = []
    aggregate_wilcoxon = []

    for problem in PROBLEMS:
        prob_dir = os.path.join(OUT_ROOT, problem)
        os.makedirs(prob_dir, exist_ok=True)

        for method, method_root in METHODS:
            print(f"  {problem} | {method}")
            bests, convs = load_problem(method_root, problem)
            if not bests:
                print(f"    [warn] no data")
                continue

            # Per-problem-per-method tables
            sum_path = os.path.join(prob_dir, f"summary_{method}.csv")
            wlx_path = os.path.join(prob_dir, f"wilcoxon_{method}.csv")
            write_summary(bests, sum_path, method, problem)
            write_wilcoxon(bests, wlx_path, problem, method)
            aggregate_summary.append(pd.read_csv(sum_path))
            aggregate_wilcoxon.append(pd.read_csv(wlx_path))

            # Plots
            plot_convergence(convs, problem, method,
                             os.path.join(prob_dir, f"convergence_{method}.png"))
            plot_boxplot(bests, problem, method,
                         os.path.join(prob_dir, f"boxplot_{method}.png"))

            # Copy the raw 30-run CSVs alongside the summaries
            copy_raw_data(method_root, method, problem, OUT_ROOT)

    if aggregate_summary:
        pd.concat(aggregate_summary).to_csv(
            os.path.join(OUT_ROOT, "ALL_summary.csv"), index=False, float_format="%.6e"
        )
    if aggregate_wilcoxon:
        pd.concat(aggregate_wilcoxon).to_csv(
            os.path.join(OUT_ROOT, "ALL_wilcoxon_vs_CAO.csv"), index=False, float_format="%.6e"
        )

    print(f"\nDone. Output: {OUT_ROOT}")
    print("Layout:")
    print(f"  {OUT_ROOT}/")
    print(f"      ALL_summary.csv               (every problem * method * algo)")
    print(f"      ALL_wilcoxon_vs_CAO.csv       (CAO vs each competitor)")
    print(f"      <problem>/")
    print(f"          summary_<method>.csv")
    print(f"          wilcoxon_<method>.csv")
    print(f"          convergence_<method>.png")
    print(f"          boxplot_<method>.png")
    print(f"          <method>/<algo>/raw_runs.csv  (30 individual runs)")
    print(f"                          results.csv")
    print(f"                          convergence.csv")


if __name__ == "__main__":
    main()
