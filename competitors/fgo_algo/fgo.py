"""
FGO — Fungal Growth Optimizer.

A bio-inspired optimizer modelled on the way fungal mycelia colonise a
substrate. Each agent represents a hyphal tip moving through the search
space, and the population emulates the four canonical behaviours of
mycelial growth:

    1. Hyphal tip extension — directed growth along nutrient gradients
       (toward elite solutions), with a stochastic component for natural
       hyphal wandering.
    2. Branching — at low fitness gain, a tip branches in a fresh random
       direction to colonise unexplored areas (exploration).
    3. Anastomosis — periodic fusion of poorly performing hyphae with
       elites, modelling resource sharing across the network.
    4. Sporulation — rare long-distance dispersal using a Lévy flight
       around the global best (escape from local optima).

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


class FGO(_Base):
    """Fungal Growth Optimizer."""

    def optimize(self):
        D  = self.dim
        lb = self.lb
        ub = self.ub
        f  = self.obj_func
        N  = int(self.pop_size)
        T  = int(self.max_iter)

        # --- Hyperparameters -------------------------------------------------
        k_elite          = max(2, N // 5)   # nutrient-rich elite hyphae
        p_branch_max     = 0.30
        p_branch_min     = 0.05
        p_spore          = 0.05
        anast_interval   = 10               # generations between anastomosis
        growth_init      = 0.9
        growth_final     = 0.05

        # --- Initialise mycelium (spore germination) ------------------------
        X  = np.random.uniform(lb, ub, (N, D))
        fX = np.array([f(X[i]) for i in range(N)], dtype=float)

        bi = int(np.argmin(fX))
        best_fit = float(fX[bi])
        best_sol = X[bi].copy()
        conv = [best_fit]

        # --- Main loop -------------------------------------------------------
        for t in range(1, T + 1):
            ratio = t / T
            growth   = growth_init - (growth_init - growth_final) * ratio
            p_branch = p_branch_max - (p_branch_max - p_branch_min) * ratio

            elite_idx = np.argsort(fX)[:k_elite]

            for i in range(N):
                # ---- 1. Hyphal tip extension toward a nutrient-rich elite --
                e = elite_idx[np.random.randint(k_elite)]
                noise = np.random.randn(D)
                xn = X[i] + growth * (X[e] - X[i]) + 0.1 * growth * (ub - lb) * noise * (1 - ratio)

                # ---- 2. Branching (random colonisation) --------------------
                if np.random.rand() < p_branch:
                    branch = (ub - lb) * (np.random.rand(D) - 0.5) * (1 - ratio)
                    xn = X[i] + branch

                # ---- 4. Sporulation (rare Lévy dispersal around best) ------
                if np.random.rand() < p_spore:
                    xn = best_sol + 0.05 * (ub - lb) * _levy(D) * (1 - ratio)

                xn = np.clip(xn, lb, ub)
                fn = f(xn)

                if fn < fX[i]:
                    X[i]  = xn
                    fX[i] = fn
                    if fn < best_fit:
                        best_fit = float(fn)
                        best_sol = xn.copy()

            # ---- 3. Anastomosis: fuse worst hyphae with elites -------------
            if t % anast_interval == 0:
                worst_idx = np.argsort(fX)[-k_elite:]
                for w in worst_idx:
                    a, b = np.random.choice(elite_idx, 2, replace=False)
                    alpha = np.random.rand()
                    xn = alpha * X[a] + (1 - alpha) * X[b]
                    xn = np.clip(xn, lb, ub)
                    fn = f(xn)
                    if fn < fX[w]:
                        X[w], fX[w] = xn, fn
                        if fn < best_fit:
                            best_fit = float(fn)
                            best_sol = xn.copy()

            conv.append(best_fit)

        return best_sol, best_fit, conv
