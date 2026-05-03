"""
CAO variant that records the population's diversity at every iteration,
which is what the exploration / exploitation analysis needs.

Diversity follows the median-based definition of:
    M. Hussain, F. M. Cheung, S. Cheng, S. T. Tan.
    "On the exploration and exploitation in popular swarm-based
     metaheuristic algorithms." Neural Computing & Applications, 2018.

    Div_j(t) = (1/N) * Σ_i |x_ij(t) - median_j(t)|       (per dim j)
    Div(t)   = (1/D) * Σ_j Div_j(t)                       (population)

The optimisation logic is identical to `cao.cao.CAO_pp`; only the return
value changes (best, conv, diversity).
"""

import math
import numpy as np


def _levy_flight(dim, beta=1.5):
    num = math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (num / den) ** (1 / beta)
    u = np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    return u / (np.abs(v) ** (1 / beta))


def _chaotic_sequence(n, seed=0.7):
    seq = np.zeros(n)
    x = float(seed)
    for i in range(n):
        x = x / 0.7 if x < 0.7 else (1.0 - x) / 0.3
        x = max(1e-6, min(1.0 - 1e-6, x))
        seq[i] = x
    return seq


def _chaotic_init(n_agents, dim, lb, ub, seed=42):
    np.random.seed(seed)
    X = np.zeros((n_agents, dim))
    for i in range(n_agents):
        s0 = np.random.uniform(0.1, 0.9)
        X[i] = lb + _chaotic_sequence(dim, seed=s0) * (ub - lb)
    return X


def _obl_apply(X, lb, ub, func, frac=0.3):
    n = X.shape[0]
    n_obl = max(1, int(n * frac))
    fitness = np.array([func(X[i]) for i in range(n)])
    for i in np.argsort(fitness)[-n_obl:]:
        xo = np.clip(lb + ub - X[i], lb, ub)
        fo = func(xo)
        if fo < fitness[i]:
            X[i] = xo
            fitness[i] = fo
    return X, fitness


def _diversity(X):
    """Median-based population diversity (Hussain et al., 2018)."""
    medians = np.median(X, axis=0)            # shape (D,)
    abs_dev = np.abs(X - medians)             # shape (N, D)
    return float(np.mean(abs_dev))            # scalar


def CAO_pp_div(func, lb, ub, dim, n_agents, max_iter, seed=42):
    """CAO++ that returns (best_fitness, convergence, diversity_per_iter)."""
    np.random.seed(seed)

    X = _chaotic_init(n_agents, dim, lb, ub, seed=seed)
    X_opp = np.clip(lb + ub - X, lb, ub)
    X_all = np.vstack([X, X_opp])
    fit_all = np.array([func(X_all[i]) for i in range(2 * n_agents)])
    best_indices = np.argsort(fit_all)[:n_agents]
    X = X_all[best_indices].copy()
    fitness = fit_all[best_indices].copy()

    bi = np.argmin(fitness)
    x_best = X[bi].copy()
    f_best = fitness[bi]
    k_elite = max(3, n_agents // 5)

    conv = [f_best]
    div_curve = [_diversity(X)]
    stag = 0
    prev_best = f_best

    sigma_max    = 0.9
    lam          = 3.5
    beta_levy    = 1.5
    p_dmax       = 0.92
    p_dmin       = 0.25
    obl_interval = 20

    for t in range(max_iter):
        p   = t / max_iter
        fbc = np.min(fitness)
        fr  = np.max(fitness) - fbc + 1e-300
        st   = sigma_max * np.exp(-lam * p)
        alph = 2.0 * (1.0 - p)
        pdeg = p_dmax - (p_dmax - p_dmin) * p

        if t > 0 and t % obl_interval == 0:
            X, fitness = _obl_apply(X, lb, ub, func)
            bi2 = np.argmin(fitness)
            if fitness[bi2] < f_best:
                x_best = X[bi2].copy()
                f_best = fitness[bi2]

        eidx = np.argsort(fitness)[:k_elite]

        for i in range(n_agents):
            si = (fitness[i] - fbc) / fr

            if si > st:
                Ai = X[i] + np.random.rand(dim) * (x_best - X[i])
                dm = (np.random.rand(dim) < pdeg * si).astype(float)
                Di = Ai * (1 - dm) * np.random.uniform(0.05, 0.35, dim)
                lev = _levy_flight(dim, beta_levy)
                lsc = 0.01 * (ub - lb) * (1 - p) ** 2
                ei = eidx[np.random.randint(k_elite)]
                xn = Di + alph * (x_best - Di) + (1 - alph) * (X[ei] - Di) + lsc * lev
            else:
                lsc = 0.001 * (ub - lb) * (1 - p)
                xn = (X[i] + alph * np.random.rand(dim) * (x_best - X[i])
                      + lsc * _levy_flight(dim, beta_levy))

            xn = np.clip(xn, lb, ub)
            fn = func(xn)
            if fn < fitness[i]:
                X[i] = xn
                fitness[i] = fn
                if fn < f_best:
                    x_best = xn.copy()
                    f_best = fn

        if f_best >= prev_best - 1e-15:
            stag += 1
        else:
            stag = 0
        prev_best = f_best

        if stag >= 10:
            for wi in np.argsort(fitness)[-max(1, n_agents // 5):]:
                lsc = 0.05 * (ub - lb) * (1 - p)
                xj = np.clip(
                    x_best
                    + np.random.rand() * np.sin(2 * np.pi * np.random.rand(dim)) * (ub - lb) * (1 - p)
                    + lsc * _levy_flight(dim, beta_levy),
                    lb, ub,
                )
                fj = func(xj)
                if fj < fitness[wi]:
                    X[wi] = xj
                    fitness[wi] = fj
                    if fj < f_best:
                        x_best = xj.copy()
                        f_best = fj
            stag = 0

        conv.append(f_best)
        div_curve.append(_diversity(X))

    return f_best, np.asarray(conv), np.asarray(div_curve)
