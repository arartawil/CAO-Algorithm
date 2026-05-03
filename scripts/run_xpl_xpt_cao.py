"""
Generate Exploration / Exploitation plots for CAO.

Runs the diversity-tracking variant of CAO_pp on a representative subset
of CEC 2017 functions (D=30) — one per benchmark category — and saves
both raw diversity CSVs and the standard XPL/XPT figures.

Output: Round1/XPL_XPT/<setting>/...
"""

import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from heurilab.core.cec2017 import CEC2017_FUNCTIONS
from xpl_xpt import CAO_pp_div, plot_xpl_xpt


POP    = 30
ITERS  = 500
N_RUNS = 10  # average diversity over a smaller number of runs to keep it cheap
DIM    = 30

OUT_ROOT = os.path.join(HERE, "Round1", "XPL_XPT", f"CEC2017_D{DIM}")

# Representative CEC 2017 functions, one per category (plus an extra hard one).
REPRESENTATIVE_INDICES = {
    0:  "Unimodal",        # F1  Bent Cigar
    1:  "Unimodal",        # F3  Zakharov
    2:  "Multimodal",      # F4  Rosenbrock
    8:  "Multimodal",      # F10 Schwefel
    13: "Hybrid",          # F15 Hybrid 5
    16: "Hybrid",          # F18 Hybrid 8
    19: "Composition",     # F21 Composition 1
    23: "Composition",     # F25 Composition 5
    27: "Composition",     # F29 Composition 9
}


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    summary_rows = []

    for idx, category in REPRESENTATIVE_INDICES.items():
        name, fobj, lb, ub, _default_dim = CEC2017_FUNCTIONS[idx]
        print(f"\n=== {name}  ({category}) ===")

        # Average diversity over N_RUNS runs (for a smoother curve)
        diversity_runs = []
        for r in range(N_RUNS):
            _best, _conv, div = CAO_pp_div(
                func=fobj, lb=lb, ub=ub, dim=DIM,
                n_agents=POP, max_iter=ITERS, seed=42 + r,
            )
            diversity_runs.append(div)
            print(f"  run {r+1}/{N_RUNS}  Div(0)={div[0]:.3e}  Div(end)={div[-1]:.3e}")

        mean_div = np.mean(diversity_runs, axis=0)

        # Save raw diversity per iteration as CSV
        csv_path = os.path.join(OUT_ROOT, f"{name}_diversity.csv")
        pd.DataFrame({
            "Iteration": np.arange(len(mean_div)),
            "Diversity": mean_div,
        }).to_csv(csv_path, index=False)

        # Plot XPL / XPT
        png_path = os.path.join(OUT_ROOT, f"{name}_xpl_xpt.png")
        plot_xpl_xpt(mean_div, title=f"{name}  ({category}, D={DIM})",
                     save_path=png_path)

        # Track summary stats
        from xpl_xpt import compute_xpl_xpt
        xpl, xpt = compute_xpl_xpt(mean_div)
        summary_rows.append({
            "Function": name,
            "Category": category,
            "Mean_XPL_%": float(xpl.mean()),
            "Mean_XPT_%": float(xpt.mean()),
            "XPL_at_iter0_%":   float(xpl[0]),
            "XPL_at_iter_end_%": float(xpl[-1]),
        })

    # Overall summary table
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(OUT_ROOT, "summary_xpl_xpt.csv"), index=False, float_format="%.2f"
    )
    print(f"\nDone. Output: {OUT_ROOT}")


if __name__ == "__main__":
    main()
