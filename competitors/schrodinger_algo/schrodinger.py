"""
SOA — Schrödinger-Inspired Optimizer.

A quantum-mechanics-inspired metaheuristic. Each agent is treated as a
quantum particle bound in a delta-potential well derived from the
time-independent Schrödinger equation. This is the same wave-function
formulation that underlies Quantum-Behaved PSO (Sun, Feng & Xu, 2004).

Per iteration:
    - Compute the *mean best* (mbest) — the collective wave-function
      centre across personal bests.
    - For each agent i:
        * sample a stochastic attractor `p_i = φ·pbest_i + (1−φ)·gbest`
        * draw u ~ U(0,1) (wave-function amplitude)
        * sample new position from the delta-potential well distribution:
              x_new = p_i ± (L/α) · ln(1/u)
          where L = |mbest − x_i| and α is a contraction-expansion
          coefficient that decays over iterations.

Wrapped as a heurilab-compatible algorithm class.
"""

import numpy as np
from heurilab.algorithms.base import _Base


class SOA(_Base):
    """Schrödinger-Inspired Optimizer (delta-potential well sampler)."""

    def optimize(self):
        D  = self.dim
        lb = self.lb
        ub = self.ub
        f  = self.obj_func
        N  = int(self.pop_size)
        T  = int(self.max_iter)

        # --- Initialise ------------------------------------------------------
        X  = np.random.uniform(lb, ub, (N, D))
        fX = np.array([f(X[i]) for i in range(N)], dtype=float)

        pbest  = X.copy()
        fpbest = fX.copy()

        bi = int(np.argmin(fpbest))
        best_fit = float(fpbest[bi])
        best_sol = pbest[bi].copy()
        conv = [best_fit]

        # --- Main loop -------------------------------------------------------
        for t in range(1, T + 1):
            # Contraction-expansion coefficient: linearly 1.0 → 0.5
            alpha = 1.0 - 0.5 * (t / T)

            # Collective wave-function centre
            mbest = np.mean(pbest, axis=0)

            for i in range(N):
                phi = np.random.rand(D)
                p_i = phi * pbest[i] + (1.0 - phi) * best_sol

                u = np.random.rand(D)
                u = np.clip(u, 1e-10, 1.0 - 1e-10)
                L = np.abs(mbest - X[i]) / alpha

                sign = np.where(np.random.rand(D) > 0.5, 1.0, -1.0)
                xn = p_i + sign * L * np.log(1.0 / u)

                xn = np.clip(xn, lb, ub)
                fn = f(xn)

                X[i]  = xn
                fX[i] = fn

                # Wave-function "collapse" → personal-best update
                if fn < fpbest[i]:
                    pbest[i]  = xn.copy()
                    fpbest[i] = fn
                    if fn < best_fit:
                        best_fit = float(fn)
                        best_sol = xn.copy()

            conv.append(best_fit)

        return best_sol, best_fit, conv
