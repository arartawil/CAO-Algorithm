"""
OOA — Octopus Optimization Algorithm.

A bio-inspired metaheuristic that emulates the hunting and survival
behaviours of an octopus. Each agent uses one of four tentacle
strategies per iteration, plus an "ink-escape" Lévy jump on stagnation.

Tentacle strategies
-------------------
  1. Predation   — lunge toward the global best (exploitation).
  2. Camouflage  — blend with a random elite while pushing away from
                   the worst (positive + negative reinforcement).
  3. Stretch     — long-reach tentacle in a random direction
                   (exploration), with reach decaying over time.
  4. Sucker grip — small Gaussian refinement around the current pose.

Ink escape
----------
After persistent stagnation, the octopus releases an "ink cloud" and
relocates near the global best via a Lévy flight, breaking out of
local optima.

Wrapped as a heurilab-compatible algorithm class.
"""

import math
import numpy as np
from heurilab.algorithms.base import _Base


def _levy(dim, beta=1.5):
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (num / den) ** (1 / beta)
    u = np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    return u / (np.abs(v) ** (1 / beta))


class OOA(_Base):
    """Octopus Optimization Algorithm."""

    def optimize(self):
        D  = self.dim
        lb = self.lb
        ub = self.ub
        f  = self.obj_func
        N  = int(self.pop_size)
        T  = int(self.max_iter)

        # --- Hyperparameters -------------------------------------------------
        elite_frac      = 0.25                # top fraction used as elites
        stag_threshold  = 8                   # ink-escape after this many fails
        reach_init      = 0.5                 # tentacle reach (fraction of span)
        ink_scale       = 0.10

        # --- Initialise ------------------------------------------------------
        X  = np.random.uniform(lb, ub, (N, D))
        fX = np.array([f(X[i]) for i in range(N)], dtype=float)

        bi = int(np.argmin(fX))
        best_fit = float(fX[bi])
        best_sol = X[bi].copy()
        conv = [best_fit]

        stag = np.zeros(N, dtype=int)

        # --- Main loop -------------------------------------------------------
        for t in range(1, T + 1):
            ratio = t / T
            reach = reach_init * (1.0 - ratio)
            n_elite = max(2, int(elite_frac * N))
            order = np.argsort(fX)
            elites = order[:n_elite]
            worst  = order[-1]

            for i in range(N):
                # ---- Ink escape (overrides regular tentacle) ---------------
                if stag[i] >= stag_threshold:
                    xn = best_sol + ink_scale * (ub - lb) * _levy(D)
                    stag[i] = 0
                else:
                    arm = np.random.randint(4)
                    if arm == 0:    # Predation
                        xn = X[i] + np.random.rand(D) * (best_sol - X[i])
                    elif arm == 1:  # Camouflage
                        e = X[elites[np.random.randint(n_elite)]]
                        xn = (X[i]
                              + np.random.rand(D) * (e - X[i])
                              - np.random.rand(D) * (X[i] - X[worst]) * 0.5)
                    elif arm == 2:  # Stretch
                        xn = X[i] + reach * (ub - lb) * np.random.randn(D)
                    else:           # Sucker grip
                        xn = X[i] + 0.05 * reach * (ub - lb) * np.random.randn(D)

                xn = np.clip(xn, lb, ub)
                fn = f(xn)

                if fn < fX[i]:
                    X[i]  = xn
                    fX[i] = fn
                    stag[i] = 0
                    if fn < best_fit:
                        best_fit = float(fn)
                        best_sol = xn.copy()
                else:
                    stag[i] += 1

            conv.append(best_fit)

        return best_sol, best_fit, conv
