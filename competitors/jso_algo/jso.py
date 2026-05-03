"""
jSO — Single Objective Real-Parameter Optimization, CEC 2017 runner-up.

Reference:
    J. Brest, M. S. Maucec, B. Boskovic.
    "Single Objective Real-Parameter Optimization: Algorithm jSO".
    IEEE CEC 2017.

jSO is an improvement over iL-SHADE / L-SHADE built on:
    - current-to-pBest-w/1 mutation with weighted F (Fw)
    - external archive A
    - historical memory of (CR, F) with weighted Lehmer mean updates
    - time-dependent CR floor and F cap during early evaluations
    - linear population size reduction (LPSR)

Wrapped as a heurilab-compatible algorithm class so it can be driven by
`heurilab.run_experiment(...)`.
"""

import numpy as np
from heurilab.algorithms.base import _Base

_TERMINAL = -1.0  # M_CR terminal-value sentinel (⊥ in the paper)


class jSO(_Base):
    """jSO algorithm. Total budget = pop_size * max_iter function evaluations."""

    def optimize(self):
        D = self.dim
        lb = self.lb
        ub = self.ub
        f = self.obj_func

        N_init   = int(self.pop_size)
        N_min    = 4
        H        = 5
        max_FES  = int(self.pop_size * self.max_iter)
        p_max    = 0.25
        p_min    = p_max / 2.0
        arc_rate = 1.0   # |A| / N

        # --- Initial population ---------------------------------------------
        N  = N_init
        X  = np.random.uniform(lb, ub, (N, D))
        fX = np.array([f(X[i]) for i in range(N)], dtype=float)
        FES = N

        # --- Historical memory (jSO terminal slot at H-1) -------------------
        M_CR = np.full(H, 0.8)
        M_F  = np.full(H, 0.3)
        M_CR[H - 1] = 0.9
        M_F [H - 1] = 0.9
        k = 0  # memory write pointer (cycles through 0..H-2)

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
            ratio = FES / max_FES

            # Linearly decreasing pBest fraction
            p = p_max + (p_min - p_max) * ratio
            pN = max(2, int(round(p * N)))

            # Combined pool for r2 (X ∪ A)
            combined = np.vstack([X, A]) if len(A) else X

            new_X  = X.copy()
            new_fX = fX.copy()

            for i in range(N):
                # ---- Sample CR ---------------------------------------------
                r = np.random.randint(H)
                if M_CR[r] == _TERMINAL:
                    CR_i = 0.0
                else:
                    CR_i = float(np.clip(np.random.normal(M_CR[r], 0.1), 0.0, 1.0))

                # CR floor for early evaluations
                if FES < 0.25 * max_FES:
                    CR_i = max(CR_i, 0.7)
                elif FES < 0.5 * max_FES:
                    CR_i = max(CR_i, 0.6)

                # ---- Sample F (Cauchy, resample on F<=0; cap at 1) ---------
                while True:
                    F_i = M_F[r] + 0.1 * np.tan(np.pi * (np.random.rand() - 0.5))
                    if F_i > 0:
                        break
                F_i = min(F_i, 1.0)
                if FES < 0.6 * max_FES and F_i > 0.7:
                    F_i = 0.7

                # ---- Fw schedule -------------------------------------------
                if FES < 0.2 * max_FES:
                    Fw = 0.7 * F_i
                elif FES < 0.4 * max_FES:
                    Fw = 0.8 * F_i
                else:
                    Fw = 1.2 * F_i

                # ---- Indices: pBest, r1, r2 --------------------------------
                pBest = sorted_idx[np.random.randint(pN)]

                r1 = np.random.randint(N)
                while r1 == i:
                    r1 = np.random.randint(N)

                while True:
                    r2 = np.random.randint(len(combined))
                    if r2 != i and r2 != r1:
                        break

                # ---- Mutation: current-to-pBest-w/1 with archive -----------
                v = X[i] + Fw * (X[pBest] - X[i]) + F_i * (X[r1] - combined[r2])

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
                        # Push parent to archive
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

                # Weighted Lehmer mean for F
                num_F = float(np.sum(w * S_F_arr * S_F_arr))
                den_F = float(np.sum(w * S_F_arr))
                meanWL_F = num_F / den_F if den_F > 1e-30 else M_F[k]

                if M_CR[k] == _TERMINAL or S_CR_arr.max() == 0.0:
                    M_CR[k] = _TERMINAL
                else:
                    num_CR = float(np.sum(w * S_CR_arr * S_CR_arr))
                    den_CR = float(np.sum(w * S_CR_arr))
                    meanWL_CR = num_CR / den_CR if den_CR > 1e-30 else M_CR[k]
                    M_CR[k] = 0.5 * (M_CR[k] + meanWL_CR)

                M_F[k] = 0.5 * (M_F[k] + meanWL_F)

                k = (k + 1) % (H - 1)  # never overwrite the terminal slot

            # ---- Linear population size reduction --------------------------
            N_new = int(round((N_min - N_init) * FES / max_FES + N_init))
            N_new = max(N_min, N_new)
            if N > N_new:
                drop = N - N_new
                worst = np.argsort(fX)[-drop:]
                keep  = np.setdiff1d(np.arange(N), worst)
                X, fX = X[keep], fX[keep]
                N = N_new
                # Trim archive to new max size
                arc_max = int(round(arc_rate * N))
                if len(A) > arc_max:
                    keep_A = np.random.choice(len(A), arc_max, replace=False)
                    A = A[keep_A]

            conv.append(best_fit)

        return best_sol, best_fit, conv
