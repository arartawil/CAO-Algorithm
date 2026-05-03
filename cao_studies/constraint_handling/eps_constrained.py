"""
ε-constrained method for constraint handling.

Reference:
    T. Takahama, S. Sakai. "Constrained optimization by the ε-constrained
    differential evolution with gradient-based mutation and feasible elites."
    IEEE CEC 2006.

Idea:
    For each candidate x compute:
        f(x)  — base objective (cost / weight / …)
        φ(x)  — total constraint violation = Σ max(0, g_i(x))²
    Compare two candidates with the ε-level rule:
        (f1, φ1) ≤_ε (f2, φ2)  ⟺
            (φ1 ≤ ε AND φ2 ≤ ε  →  f1 ≤ f2)
            OR (φ1 = φ2          →  f1 ≤ f2)
            OR  φ1 < φ2          (otherwise rank by violation)
    The ε threshold decays from φ(x_θ) at t=0 to 0 at t = T_c·max_iter:
        ε(t) = ε(0) · (1 - t / (T_c · max_iter))^α   for t < T_c·max_iter
             = 0                                       for t ≥ T_c·max_iter

    This lets infeasible-but-promising candidates survive the early
    iterations, then forces strict feasibility late in the run.

API
---
Heurilab calls `obj_func(x) -> float`, so we expose ε-comparison through
a *scalar* surrogate fitness:

    surrogate(x) =  f(x)                    if φ(x) ≤ ε(t)   (feasible at ε)
                    BIG + φ(x)              otherwise

With BIG large enough (default 1e10) every infeasible point ranks worse
than every feasible point, and infeasibles are sorted by their violation
— which is exactly the ε-level rule expressed as a scalar minimisation.

The class instance keeps a per-call counter so it can estimate the
current iteration as `t = calls // pop_size`. Counters are reset between
runs so each `optimize()` starts fresh.
"""

import numpy as np


# ─── ε-constrained wrapper ────────────────────────────────────────────────

class EpsConstrained:
    """
    Wraps a problem `(f, g_list) = problem_split(x)` into a heurilab-style
    `__call__(x) -> float` with ε-constrained selection baked in.
    """

    def __init__(self, problem_split, pop_size, max_iter,
                 T_c=0.2, alpha=6.0, BIG=1e10):
        self.problem  = problem_split
        self.pop_size = int(pop_size)
        self.max_iter = int(max_iter)
        self.T_c      = float(T_c)     # fraction of max_iter when ε hits 0
        self.alpha    = float(alpha)   # decay shape (paper recommends 2..6)
        self.BIG      = float(BIG)
        self.reset()

    def reset(self):
        self.calls   = 0
        self.eps0    = None  # set on the very first call to the initial CV

    def _epsilon(self):
        """Current ε(t) given the running call count."""
        if self.eps0 is None or self.eps0 == 0:
            return 0.0
        t = self.calls // self.pop_size
        T = self.T_c * self.max_iter
        if t >= T:
            return 0.0
        return self.eps0 * (1.0 - t / T) ** self.alpha

    def __call__(self, x):
        f, g_list = self.problem(x)
        cv = sum(max(0.0, gi) ** 2 for gi in g_list)

        # Initialise ε(0) from the first candidate's violation.
        if self.eps0 is None:
            self.eps0 = float(cv)

        eps_t = self._epsilon()
        self.calls += 1

        if cv <= eps_t:
            return float(f)
        return self.BIG + float(cv)


# ─── Engineering problems in (f, g_list) form ─────────────────────────────

def _pressure_vessel_split(x):
    x1, x2, x3, x4 = x[0], x[1], x[2], x[3]
    f = (0.6224 * x1 * x3 * x4 + 1.7781 * x2 * x3 ** 2
         + 3.1661 * x1 ** 2 * x4 + 19.84 * x1 ** 2 * x3)
    g = [
        -x1 + 0.0193 * x3,
        -x2 + 0.00954 * x3,
        -np.pi * x3 ** 2 * x4 - (4.0 / 3.0) * np.pi * x3 ** 3 + 1296000.0,
        x4 - 240.0,
    ]
    return f, g


def _welded_beam_split(x):
    h, l, t, b = x[0], x[1], x[2], x[3]
    f = 1.10471 * h ** 2 * l + 0.04811 * t * b * (14.0 + l)
    M = 6000.0 * (14.0 + l / 2.0)
    R = np.sqrt(l ** 2 / 4.0 + ((h + t) / 2.0) ** 2)
    J = 2.0 * (np.sqrt(2.0) * h * l * (l ** 2 / 12.0 + ((h + t) / 2.0) ** 2))
    tau1 = 6000.0 / (np.sqrt(2.0) * h * l) if (h * l) > 0 else 1e30
    tau2 = M * R / J if J != 0 else 1e30
    tau = np.sqrt(tau1 ** 2 + 2.0 * tau1 * tau2 * l / (2.0 * R) + tau2 ** 2)
    sigma = 504000.0 / (t ** 2 * b) if (t * b) > 0 else 1e30
    Pc = 64746.022 * (1.0 - 0.0282346 * t) * t * b ** 3 if b > 0 else 0.0
    delta = 2.1952 / (t ** 3 * b) if (t * b) > 0 else 1e30
    g = [
        tau - 13600.0,
        sigma - 30000.0,
        h - b,
        0.10471 * h ** 2 + 0.04811 * t * b * (14.0 + l) - 5.0,
        0.125 - h,
        delta - 0.25,
        6000.0 - Pc,
    ]
    return f, g


def _spring_split(x):
    d, D, N = x[0], x[1], x[2]
    f = (N + 2.0) * D * d ** 2
    g1 = 1.0 - D ** 3 * N / (71785.0 * d ** 4) if d > 0 else 1e30
    den = 12566.0 * (D * d ** 3 - d ** 4)
    g2 = ((4.0 * D ** 2 - d * D) / den + 1.0 / (5108.0 * d ** 2) - 1.0
          if (den != 0 and d > 0) else 1e30)
    g3 = 1.0 - 140.45 * d / (D ** 2 * N) if (D * N) > 0 else 1e30
    g4 = (d + D) / 1.5 - 1.0
    return f, [g1, g2, g3, g4]


def _speed_reducer_split(x):
    x1, x2, x3, x4, x5, x6, x7 = x[0], x[1], x[2], x[3], x[4], x[5], x[6]
    f = (0.7854 * x1 * x2 ** 2 * (3.3333 * x3 ** 2 + 14.9334 * x3 - 43.0934)
         - 1.508 * x1 * (x6 ** 2 + x7 ** 2)
         + 7.4777 * (x6 ** 3 + x7 ** 3)
         + 0.7854 * (x4 * x6 ** 2 + x5 * x7 ** 2))
    g = [
        27.0  / (x1 * x2 ** 2 * x3) - 1.0,
        397.5 / (x1 * x2 ** 2 * x3 ** 2) - 1.0,
        1.93  * x4 ** 3 / (x2 * x3 * x6 ** 4) - 1.0,
        1.93  * x5 ** 3 / (x2 * x3 * x7 ** 4) - 1.0,
        np.sqrt((745.0 * x4 / (x2 * x3)) ** 2 + 16.9e6) / (110.0 * x6 ** 3) - 1.0,
        np.sqrt((745.0 * x5 / (x2 * x3)) ** 2 + 157.5e6) / (85.0 * x7 ** 3) - 1.0,
        x2 * x3 / 40.0 - 1.0,
        5.0 * x2 / x1 - 1.0,
        x1 / (12.0 * x2) - 1.0,
        (1.5 * x6 + 1.9) / x4 - 1.0,
        (1.1 * x7 + 1.9) / x5 - 1.0,
    ]
    return f, g


def _three_bar_truss_split(x):
    x1, x2 = x[0], x[1]
    L, P, sigma = 100.0, 2.0, 2.0
    if x1 <= 0 or x2 <= 0:
        return 1e10, [1e10]
    f = (2.0 * np.sqrt(2.0) * x1 + x2) * L
    denom = np.sqrt(2.0) * x1 ** 2 + 2.0 * x1 * x2
    g = [
        (np.sqrt(2.0) * x1 + x2) / denom * P - sigma,
        x2 / denom * P - sigma,
        1.0 / (np.sqrt(2.0) * x2 + x1) * P - sigma,
    ]
    return f, g


def _cantilever_beam_split(x):
    x1, x2, x3, x4, x5 = x[0], x[1], x[2], x[3], x[4]
    if min(x1, x2, x3, x4, x5) <= 0:
        return 1e10, [1e10]
    f = 0.0624 * (x1 + x2 + x3 + x4 + x5)
    g1 = (61.0 / x1 ** 3 + 37.0 / x2 ** 3 + 19.0 / x3 ** 3
          + 7.0 / x4 ** 3 + 1.0 / x5 ** 3 - 1.0)
    return f, [g1]


# ─── Public registry: all 6 problems in split form + bounds ────────────────
ENG_PROBLEMS_EPS = [
    ("Pressure_Vessel", _pressure_vessel_split, 4,
     [0.0625, 0.0625, 10.0, 10.0], [6.1875, 6.1875, 200.0, 200.0]),
    ("Welded_Beam", _welded_beam_split, 4,
     [0.1, 0.1, 0.1, 0.1], [2.0, 10.0, 10.0, 2.0]),
    ("Spring", _spring_split, 3,
     [0.05, 0.25, 2.0], [2.0, 1.3, 15.0]),
    ("Speed_Reducer", _speed_reducer_split, 7,
     [2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0],
     [3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5]),
    ("Three_Bar_Truss", _three_bar_truss_split, 2,
     [0.0, 0.0], [1.0, 1.0]),
    ("Cantilever_Beam", _cantilever_beam_split, 5,
     [0.01, 0.01, 0.01, 0.01, 0.01], [100.0, 100.0, 100.0, 100.0, 100.0]),
]
