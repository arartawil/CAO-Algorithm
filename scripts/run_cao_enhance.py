"""
Run heurilab's `analyzer.enhance` on CAO.

Produces:
  - <out>/CAO_report.txt
  - <out>/CAO_scores.png        (horizontal bar chart of scores)
  - <out>/CAO_radar.png         (performance radar)
  - <out>/CAO_convergence.png   (per-test convergence curves)
  - <out>/CAO_diversity.png     (population diversity curves)
"""

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "CAO-Algorithm"))

from heurilab.analyzer import enhance, cec2017_benchmarks
from heurilab.algorithms.base import _Base

from cao.cao import CAO_pp


class CAO(_Base):
    """heurilab-compatible wrapper around CAO_pp; algo name shown as 'CAO'."""
    def optimize(self):
        lb = float(np.min(self.lb))
        ub = float(np.max(self.ub))
        seed = int(np.random.randint(0, 2 ** 31 - 1))
        best_fit, conv = CAO_pp(
            func=self.obj_func, lb=lb, ub=ub, dim=self.dim,
            n_agents=self.pop_size, max_iter=self.max_iter, seed=seed,
        )
        return np.full(self.dim, np.nan), float(best_fit), conv


if __name__ == "__main__":
    out_dir = os.path.join(HERE, "Round1", "ENHANCE_CAO")
    os.makedirs(out_dir, exist_ok=True)

    # Default 6-function diagnostic suite — fast.
    enhance(
        algorithm=("CAO", CAO),
        output_dir=out_dir,
        pop_size=30,
        max_iter=500,
        n_runs=10,
    )
