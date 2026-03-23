"""
Cell Autophagy Optimization Algorithm (CAO++)

A novel bio-inspired metaheuristic optimizer based on the biological process
of cellular autophagy — self-degradation and recycling of damaged cellular
components to maintain homeostasis and adapt to stress.

Key mechanisms:
    - Chaotic initialization with opposition-based learning (OBL)
    - Adaptive stress threshold for autophagy activation
    - Levy flight perturbation for exploration
    - Elite-guided recycling for exploitation
    - Stagnation-triggered restart for escaping local optima
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _levy_flight(dim, beta=1.5):
    """Generate a Levy flight step vector."""
    num = math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (num / den) ** (1 / beta)
    u = np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    return u / (np.abs(v) ** (1 / beta))


def _chaotic_sequence(n, seed=0.7):
    """Generate a chaotic sequence using the tent map."""
    seq = np.zeros(n)
    x = float(seed)
    for i in range(n):
        x = x / 0.7 if x < 0.7 else (1.0 - x) / 0.3
        x = max(1e-6, min(1.0 - 1e-6, x))
        seq[i] = x
    return seq


def _chaotic_init(n_agents, dim, lb, ub, seed=42):
    """Initialize population using chaotic sequences for better coverage."""
    np.random.seed(seed)
    X = np.zeros((n_agents, dim))
    for i in range(n_agents):
        s0 = np.random.uniform(0.1, 0.9)
        X[i] = lb + _chaotic_sequence(dim, seed=s0) * (ub - lb)
    return X


def _obl_apply(X, lb, ub, func, frac=0.3):
    """Apply opposition-based learning to the worst fraction of the population."""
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


# ---------------------------------------------------------------------------
#  CAO++ Main Algorithm
# ---------------------------------------------------------------------------

def CAO_pp(func, lb, ub, dim, n_agents, max_iter, seed=42):
    """
    Cell Autophagy Optimization Algorithm (CAO++).

    Parameters
    ----------
    func : callable
        Objective function to minimize.  Signature: f(x) -> float.
    lb : float
        Lower bound of the search space.
    ub : float
        Upper bound of the search space.
    dim : int
        Dimensionality of the problem.
    n_agents : int
        Population size.
    max_iter : int
        Maximum number of iterations.
    seed : int, optional
        Random seed for reproducibility (default 42).

    Returns
    -------
    best_fitness : float
        Best objective value found.
    convergence : list[float]
        Best fitness at each iteration (length = max_iter + 1).
    """
    np.random.seed(seed)

    # --- Chaotic initialization + OBL ---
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
    stag = 0
    prev_best = f_best

    # --- Hyperparameters ---
    sigma_max = 0.9
    lam = 3.5
    beta_levy = 1.5
    p_dmax = 0.92
    p_dmin = 0.25
    obl_interval = 20

    for t in range(max_iter):
        p = t / max_iter
        fw = np.max(fitness)
        fbc = np.min(fitness)
        fr = fw - fbc + 1e-300

        # Adaptive stress threshold
        st = sigma_max * np.exp(-lam * p)
        # Exploration-exploitation balance factor
        alph = 2.0 * (1.0 - p)
        # Degradation probability
        pdeg = p_dmax - (p_dmax - p_dmin) * p

        # Periodic OBL refresh
        if t > 0 and t % obl_interval == 0:
            X, fitness = _obl_apply(X, lb, ub, func)
            bi2 = np.argmin(fitness)
            if fitness[bi2] < f_best:
                x_best = X[bi2].copy()
                f_best = fitness[bi2]

        eidx = np.argsort(fitness)[:k_elite]

        for i in range(n_agents):
            si = (fitness[i] - fbc) / fr  # normalised stress indicator

            if si > st:
                # --- Autophagy phase: degrade and recycle ---
                Ai = X[i] + np.random.rand(dim) * (x_best - X[i])
                dm = (np.random.rand(dim) < pdeg * si).astype(float)
                Di = Ai * (1 - dm) * np.random.uniform(0.05, 0.35, dim)
                lev = _levy_flight(dim, beta_levy)
                lsc = 0.01 * (ub - lb) * (1 - p) ** 2
                ei = eidx[np.random.randint(k_elite)]
                xn = Di + alph * (x_best - Di) + (1 - alph) * (X[ei] - Di) + lsc * lev
            else:
                # --- Normal metabolism: local refinement ---
                lsc = 0.001 * (ub - lb) * (1 - p)
                xn = (X[i]
                      + alph * np.random.rand(dim) * (x_best - X[i])
                      + lsc * _levy_flight(dim, beta_levy))

            xn = np.clip(xn, lb, ub)
            fn = func(xn)
            if fn < fitness[i]:
                X[i] = xn
                fitness[i] = fn
                if fn < f_best:
                    x_best = xn.copy()
                    f_best = fn

        # --- Stagnation restart ---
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

    return f_best, conv
