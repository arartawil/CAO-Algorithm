"""
L-SHADE — Success-History based Adaptive Differential Evolution
with Linear Population Size Reduction.

Reference:
    R. Tanabe, A. S. Fukunaga.
    "Improving the Search Performance of SHADE Using Linear Population
    Size Reduction". IEEE CEC 2014.

Core ingredients:
    - current-to-pBest/1 mutation with external archive A
    - historical memory of (CR, F) updated via weighted Lehmer mean
    - Linear Population Size Reduction (LPSR) from N_init down to N_min
    - midpoint-with-parent boundary handling
    - binomial crossover

Wrapped as a heurilab-compatible algorithm class.
"""

import numpy as np
from heurilab.algorithms.base import _Base


class LSHADE(_Base):
    """L-SHADE algorithm. Total budget = pop_size * max_iter evaluations."""

    def optimize(self):
        D = self.dim
        lb = self.lb
        ub = self.ub
        f  = self.obj_func

        N_init   = int(self.pop_size)
        N_min    = 4
        H        = 6
        max_FES  = int(self.pop_size * self.max_iter)
        p_best_rate = 0.11
        arc_rate    = 2.6   # |A| = arc_rate * N

        # --- Initial population ---------------------------------------------
        N  = N_init
        X  = np.random.uniform(lb, ub, (N, D))
        fX = np.array([f(X[i]) for i in range(N)], dtype=float)
        FES = N

        # --- Historical memory ----------------------------------------------
        M_CR = np.full(H, 0.5)
        M_F  = np.full(H, 0.5)
        k = 0  # write pointer (cycles 0..H-1)

        # --- Archive --------------------------------------------------------
        A = np.empty((0, D))

        # --- Best so far ----------------------------------------------------
        bi = int(np.argmin(fX))
        best_fit = float(fX[bi])
        best_sol = X[bi].copy()
        conv = [best_fit]

        # --- Main loop ------------------------------------------------------
        while FES < max_FES:
            S_CR, S_F, S_df = [], [], []

            sorted_idx = np.argsort(fX)
            pN = max(2, int(round(p_best_rate * N)))
            combined = np.vstack([X, A]) if len(A) else X

            new_X  = X.copy()
            new_fX = fX.copy()

            for i in range(N):
                # ---- Sample CR and F from memory ---------------------------
                r = np.random.randint(H)

                CR_i = float(np.clip(np.random.normal(M_CR[r], 0.1), 0.0, 1.0))

                while True:
                    F_i = M_F[r] + 0.1 * np.tan(np.pi * (np.random.rand() - 0.5))
                    if F_i > 0:
                        break
                F_i = min(F_i, 1.0)

                # ---- Indices: pBest, r1, r2 --------------------------------
                pBest = sorted_idx[np.random.randint(pN)]

                r1 = np.random.randint(N)
                while r1 == i:
                    r1 = np.random.randint(N)

                while True:
                    r2 = np.random.randint(len(combined))
                    if r2 != i and r2 != r1:
                        break

                # ---- Mutation: current-to-pBest/1 with archive -------------
                v = X[i] + F_i * (X[pBest] - X[i]) + F_i * (X[r1] - combined[r2])

                # ---- Bound handling: midpoint with parent ------------------
                v = np.where(v < lb, (lb + X[i]) / 2.0, v)
                v = np.where(v > ub, (ub + X[i]) / 2.0, v)

                # ---- Binomial crossover ------------------------------------
                u = X[i].copy()
                jrand = np.random.randint(D)
                mask = np.random.rand(D) < CR_i
                mask[jrand] = True
                u[mask] = v[mask]

                # ---- Evaluate & select -------------------------------------
                fu = f(u)
                FES += 1

                if fu <= fX[i]:
                    new_X[i]  = u
                    new_fX[i] = fu
                    if fu < fX[i]:
                        if len(A) < int(round(arc_rate * N)):
                            A = np.vstack([A, X[i:i + 1]])
                        elif len(A) > 0:
                            A[np.random.randint(len(A))] = X[i]
                        S_CR.append(CR_i)
                        S_F.append(F_i)
                        S_df.append(fX[i] - fu)
                    if fu < best_fit:
                        best_fit = float(fu)
                        best_sol = u.copy()

                if FES >= max_FES:
                    break

            X, fX = new_X, new_fX

            # ---- Memory update (weighted Lehmer mean) ----------------------
            if len(S_CR) > 0:
                w = np.array(S_df, dtype=float)
                w = w / max(w.sum(), 1e-30)
                S_CR_arr = np.array(S_CR)
                S_F_arr  = np.array(S_F)

                num_F = float(np.sum(w * S_F_arr * S_F_arr))
                den_F = float(np.sum(w * S_F_arr))
                M_F[k] = num_F / den_F if den_F > 1e-30 else M_F[k]

                if S_CR_arr.max() > 0.0:
                    num_CR = float(np.sum(w * S_CR_arr * S_CR_arr))
                    den_CR = float(np.sum(w * S_CR_arr))
                    M_CR[k] = num_CR / den_CR if den_CR > 1e-30 else M_CR[k]

                k = (k + 1) % H

            # ---- Linear population size reduction --------------------------
            N_new = int(round((N_min - N_init) * FES / max_FES + N_init))
            N_new = max(N_min, N_new)
            if N > N_new:
                drop = N - N_new
                worst = np.argsort(fX)[-drop:]
                keep  = np.setdiff1d(np.arange(N), worst)
                X, fX = X[keep], fX[keep]
                N = N_new
                arc_max = int(round(arc_rate * N))
                if len(A) > arc_max:
                    keep_A = np.random.choice(len(A), arc_max, replace=False)
                    A = A[keep_A]

            conv.append(best_fit)

        return best_sol, best_fit, conv
