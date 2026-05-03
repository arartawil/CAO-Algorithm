"""
LAOA — Lévy-flight enhanced Arithmetic Optimization Algorithm.

Base algorithm:
    L. Abualigah, A. Diabat, S. Mirjalili, M. Abd Elaziz, A. H. Gandomi.
    "The Arithmetic Optimization Algorithm". CMAME, 2021.

Lévy-flight extension:
    A Lévy step is added on top of the AOA position update so that
    candidate solutions occasionally take long-tailed jumps around the
    current best, improving exploration on multimodal landscapes.

Wrapped as a heurilab-compatible algorithm class.
"""

import math
import numpy as np
from heurilab.algorithms.base import _Base


def _levy(dim, beta=1.5):
    """Mantegna-style Lévy flight step of length `dim`."""
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (num / den) ** (1 / beta)
    u = np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    return u / (np.abs(v) ** (1 / beta))


class LAOA(_Base):
    """Lévy-AOA. Total budget = pop_size * (max_iter + 1) evaluations."""

    def optimize(self):
        D  = self.dim
        lb = self.lb
        ub = self.ub
        f  = self.obj_func
        N  = int(self.pop_size)
        T  = int(self.max_iter)

        # --- AOA hyperparameters --------------------------------------------
        alpha   = 5.0
        mu      = 0.499
        moa_min = 0.2
        moa_max = 1.0
        eps     = 1e-12

        # --- Initialize ------------------------------------------------------
        X  = np.random.uniform(lb, ub, (N, D))
        fX = np.array([f(X[i]) for i in range(N)], dtype=float)

        bi = int(np.argmin(fX))
        best_fit = float(fX[bi])
        best_sol = X[bi].copy()
        conv = [best_fit]

        # --- Main loop -------------------------------------------------------
        for t in range(1, T + 1):
            MOA = moa_min + t * ((moa_max - moa_min) / T)
            MOP = 1.0 - (t ** (1.0 / alpha) / T ** (1.0 / alpha))

            for i in range(N):
                xn = X[i].copy()

                for j in range(D):
                    r1 = np.random.rand()
                    span = (ub[j] - lb[j]) * mu + lb[j]

                    if r1 > MOA:
                        # ---- Exploration: divide / multiply ----------------
                        if np.random.rand() > 0.5:
                            xn[j] = best_sol[j] / (MOP + eps) * span
                        else:
                            xn[j] = best_sol[j] * MOP * span
                    else:
                        # ---- Exploitation: subtract / add ------------------
                        if np.random.rand() > 0.5:
                            xn[j] = best_sol[j] - MOP * span
                        else:
                            xn[j] = best_sol[j] + MOP * span

                # ---- Lévy-flight perturbation around best ------------------
                step_scale = 0.01 * (1.0 - t / T)
                xn = xn + step_scale * _levy(D) * (xn - best_sol)

                xn = np.clip(xn, lb, ub)
                fn = f(xn)

                if fn < fX[i]:
                    X[i]  = xn
                    fX[i] = fn
                    if fn < best_fit:
                        best_fit = float(fn)
                        best_sol = xn.copy()

            conv.append(best_fit)

        return best_sol, best_fit, conv
