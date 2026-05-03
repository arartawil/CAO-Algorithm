"""
CAO++ ablation variants.

Each variant disables exactly one component of the full CAO++ algorithm
so that the contribution of every mechanism can be isolated.

Components toggled
------------------
    enable_chaotic    : chaotic (tent-map) initialisation vs. uniform random
    enable_obl        : initial + periodic Opposition-Based Learning refresh
    enable_levy       : Lévy-flight perturbation in both phases
    enable_elite      : elite-guided recycling term in the autophagy phase
    enable_restart    : stagnation-triggered restart of worst agents
    enable_autophagy  : adaptive stress threshold (autophagy vs. normal phase)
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

def CAO_pp_param(
    func, lb, ub, dim, n_agents, max_iter,
    enable_chaotic=True,
    enable_obl=True,
    enable_levy=True,
    enable_elite=True,
    enable_restart=True,
    enable_autophagy=True,
):
    """CAO++ with each mechanism toggleable for ablation study."""

    # --- Initialisation -------------------------------------------------
    if enable_chaotic:
        X = _chaotic_init(n_agents, dim, lb, ub)
    else:
        X = np.random.uniform(lb, ub, (n_agents, dim))

    if enable_obl:
        X_opp = np.clip(lb + ub - X, lb, ub)
        X_all = np.vstack([X, X_opp])
        fit_all = np.array([func(X_all[i]) for i in range(2 * n_agents)])
        best_indices = np.argsort(fit_all)[:n_agents]
        X = X_all[best_indices].copy()
        fitness = fit_all[best_indices].copy()
    else:
        fitness = np.array([func(X[i]) for i in range(n_agents)])

    bi = np.argmin(fitness)
    x_best = X[bi].copy()
    f_best = fitness[bi]
    k_elite = max(3, n_agents // 5)

    conv = [f_best]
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
        fw  = np.max(fitness)
        fbc = np.min(fitness)
        fr  = fw - fbc + 1e-300

        st   = sigma_max * np.exp(-lam * p)
        alph = 2.0 * (1.0 - p)
        pdeg = p_dmax - (p_dmax - p_dmin) * p

        # Periodic OBL refresh
        if enable_obl and t > 0 and t % obl_interval == 0:
            X, fitness = _obl_apply(X, lb, ub, func)
            bi2 = np.argmin(fitness)
            if fitness[bi2] < f_best:
                x_best = X[bi2].copy()
                f_best = fitness[bi2]

        eidx = np.argsort(fitness)[:k_elite]

        for i in range(n_agents):
            si = (fitness[i] - fbc) / fr

            if enable_autophagy and si > st:
                # Autophagy phase
                Ai  = X[i] + np.random.rand(dim) * (x_best - X[i])
                dm  = (np.random.rand(dim) < pdeg * si).astype(float)
                Di  = Ai * (1 - dm) * np.random.uniform(0.05, 0.35, dim)
                lev = _levy_flight(dim, beta_levy) if enable_levy else 0.0
                lsc = 0.01 * (ub - lb) * (1 - p) ** 2

                if enable_elite:
                    ei = eidx[np.random.randint(k_elite)]
                    xn = Di + alph * (x_best - Di) + (1 - alph) * (X[ei] - Di) + lsc * lev
                else:
                    xn = Di + alph * (x_best - Di) + lsc * lev
            else:
                # Normal metabolism / refinement
                lev = _levy_flight(dim, beta_levy) if enable_levy else 0.0
                lsc = 0.001 * (ub - lb) * (1 - p)
                xn  = X[i] + alph * np.random.rand(dim) * (x_best - X[i]) + lsc * lev

            xn = np.clip(xn, lb, ub)
            fn = func(xn)
            if fn < fitness[i]:
                X[i] = xn
                fitness[i] = fn
                if fn < f_best:
                    x_best = xn.copy()
                    f_best = fn

        # Stagnation restart
        if enable_restart:
            if f_best >= prev_best - 1e-15:
                stag += 1
            else:
                stag = 0
            prev_best = f_best

            if stag >= 10:
                for wi in np.argsort(fitness)[-max(1, n_agents // 5):]:
                    lsc = 0.05 * (ub - lb) * (1 - p)
                    lev = _levy_flight(dim, beta_levy) if enable_levy else 0.0
                    xj = np.clip(
                        x_best
                        + np.random.rand() * np.sin(2 * np.pi * np.random.rand(dim)) * (ub - lb) * (1 - p)
                        + lsc * lev,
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


# ─── heurilab-compatible class wrappers, one per variant ──────────────────

class _CAOAblationBase(_Base):
    """Base class — subclasses set TOGGLES dict to override defaults."""
    TOGGLES: dict = {}

    def optimize(self):
        lb = float(np.min(self.lb))
        ub = float(np.max(self.ub))
        np.random.seed(int(np.random.randint(0, 2**31 - 1)))
        best_fit, conv = CAO_pp_param(
            func=self.obj_func,
            lb=lb, ub=ub,
            dim=self.dim,
            n_agents=self.pop_size,
            max_iter=self.max_iter,
            **self.TOGGLES,
        )
        best_sol = np.full(self.dim, np.nan)
        return best_sol, best_fit, conv


class CAOpp_Full(_CAOAblationBase):
    TOGGLES = dict()  # all defaults = True


class CAOpp_NoChaotic(_CAOAblationBase):
    TOGGLES = dict(enable_chaotic=False)


class CAOpp_NoOBL(_CAOAblationBase):
    TOGGLES = dict(enable_obl=False)


class CAOpp_NoLevy(_CAOAblationBase):
    TOGGLES = dict(enable_levy=False)


class CAOpp_NoElite(_CAOAblationBase):
    TOGGLES = dict(enable_elite=False)


class CAOpp_NoRestart(_CAOAblationBase):
    TOGGLES = dict(enable_restart=False)


class CAOpp_NoAutophagy(_CAOAblationBase):
    TOGGLES = dict(enable_autophagy=False)
