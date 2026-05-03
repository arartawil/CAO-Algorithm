"""
CAO++ Parameter Sensitivity (one-factor-at-a-time) sweep.

Six hyperparameters of CAO++ are exposed as kwargs of `CAO_pp_sweep` so
each can be varied independently while the rest stay at their defaults.
For each parameter a small grid of alternative values is defined in
`SWEEP`; this module then builds one heurilab-compatible class per
`(parameter, value)` combination so the standard `run_experiment`
machinery can drive them.

Hyperparameters covered
-----------------------
    sigma_max     (σ_th)   : initial stress threshold
    lam           (λ)      : exponential decay rate of the stress threshold
    p_dmax        (decay)  : starting degradation probability (max)
    elite_frac             : elite-group size fraction (k_elite / N)
    obl_interval           : period (in iterations) between OBL refreshes
    worst_frac             : fraction of worst agents perturbed on stagnation
"""

import math
import numpy as np
from heurilab.algorithms.base import _Base


# ─── helpers (verbatim from cao.cao) ──────────────────────────────────────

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


def _chaotic_init(n_agents, dim, lb, ub):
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


# ─── parameterised CAO++ ───────────────────────────────────────────────────

def CAO_pp_sweep(
    func, lb, ub, dim, n_agents, max_iter,
    sigma_max     = 0.9,    # σ_th
    lam           = 3.5,    # λ
    p_dmax        = 0.92,   # decay (degradation prob start)
    p_dmin        = 0.25,
    elite_frac    = 0.20,   # k_elite / N
    obl_interval  = 20,     # OBL refresh period
    worst_frac    = 0.20,   # fraction of worst agents perturbed on stagnation
    beta_levy     = 1.5,
):
    """CAO++ with the six sensitivity-study hyperparameters exposed."""

    # --- Initialisation -------------------------------------------------
    X = _chaotic_init(n_agents, dim, lb, ub)
    X_opp = np.clip(lb + ub - X, lb, ub)
    X_all = np.vstack([X, X_opp])
    fit_all = np.array([func(X_all[i]) for i in range(2 * n_agents)])
    best_indices = np.argsort(fit_all)[:n_agents]
    X = X_all[best_indices].copy()
    fitness = fit_all[best_indices].copy()

    bi = np.argmin(fitness)
    x_best = X[bi].copy()
    f_best = fitness[bi]

    k_elite = max(3, int(round(elite_frac * n_agents)))
    n_worst = max(1, int(round(worst_frac * n_agents)))

    conv = [f_best]
    stag = 0
    prev_best = f_best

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
                xn = X[i] + alph * np.random.rand(dim) * (x_best - X[i]) + lsc * _levy_flight(dim, beta_levy)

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
            for wi in np.argsort(fitness)[-n_worst:]:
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


# ─── sweep grid ────────────────────────────────────────────────────────────

DEFAULTS = dict(
    sigma_max    = 0.9,
    lam          = 3.5,
    p_dmax       = 0.92,
    elite_frac   = 0.20,
    obl_interval = 20,
    worst_frac   = 0.20,
)

SWEEP = {
    "sigma_max":    [0.5, 0.7, 0.9, 1.1],         # σ_th
    "lam":          [1.5, 3.5, 5.5, 7.5],         # λ (decay rate of σ_th)
    "p_dmax":       [0.70, 0.85, 0.92, 0.99],     # decay (start degradation prob)
    "elite_frac":   [0.10, 0.20, 0.33, 0.50],     # elite group size
    "obl_interval": [10, 20, 40, 80],             # OBL refresh period
    "worst_frac":   [0.10, 0.20, 0.33, 0.50],     # restart worst%
}


# ─── heurilab-compatible class factory ────────────────────────────────────

class _CAOSweepBase(_Base):
    OVERRIDES: dict = {}

    def optimize(self):
        lb = float(np.min(self.lb))
        ub = float(np.max(self.ub))
        np.random.seed(int(np.random.randint(0, 2**31 - 1)))
        best_fit, conv = CAO_pp_sweep(
            func=self.obj_func,
            lb=lb, ub=ub,
            dim=self.dim,
            n_agents=self.pop_size,
            max_iter=self.max_iter,
            **self.OVERRIDES,
        )
        best_sol = np.full(self.dim, np.nan)
        return best_sol, best_fit, conv


def make_variant_cls(name, **overrides):
    cls = type(name, (_CAOSweepBase,), {"OVERRIDES": dict(overrides)})
    return cls


def _fmt_value(v):
    if isinstance(v, float):
        return str(v).replace(".", "p")
    return str(v)


# Auto-build one variant per (param, value) — name format: CAOpp_{param}_{value}
# Bind every generated class as a module-level attribute so it's pickleable
# under Windows' spawn-based multiprocessing.
import sys as _sys
_this_module = _sys.modules[__name__]

SWEEP_VARIANTS = []
for pname, vals in SWEEP.items():
    for v in vals:
        cls_name = f"CAOpp_{pname}_{_fmt_value(v)}"
        cls = make_variant_cls(cls_name, **{pname: v})
        setattr(_this_module, cls_name, cls)  # makes it pickleable
        SWEEP_VARIANTS.append((cls_name, cls))
