"""
Convert a population-diversity trace into the standard XPL / XPT curves
and render the figure.
"""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_xpl_xpt(diversity):
    """
    Hussain et al. (2018):
        XPL(t) = Div(t) / Div_max * 100         %  exploration
        XPT(t) = |Div(t) - Div_max| / Div_max * 100  %  exploitation
    """
    div = np.asarray(diversity, dtype=float)
    dmax = max(div.max(), 1e-30)
    xpl = (div / dmax) * 100.0
    xpt = (np.abs(div - dmax) / dmax) * 100.0
    return xpl, xpt


def plot_xpl_xpt(diversity, title, save_path, mark_means=True):
    xpl, xpt = compute_xpl_xpt(diversity)
    its = np.arange(len(diversity))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(its, xpl, label=f"Exploration %  (mean {xpl.mean():.1f}%)",
            color="#1f77b4", linewidth=1.6)
    ax.plot(its, xpt, label=f"Exploitation %  (mean {xpt.mean():.1f}%)",
            color="#d62728", linewidth=1.6)
    if mark_means:
        ax.axhline(xpl.mean(), color="#1f77b4", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.axhline(xpt.mean(), color="#d62728", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Percentage (%)")
    ax.set_title(f"CAO — Exploration vs Exploitation\n{title}")
    ax.set_ylim(-2, 102)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=140)
    plt.close(fig)
