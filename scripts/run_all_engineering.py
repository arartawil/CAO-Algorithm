"""
Engineering design problems — all 16 algorithms.

Problems:
    1. Pressure Vessel Design     (4 vars)
    2. Welded Beam Design         (4 vars)
    3. Tension/Compression Spring (3 vars)
    4. Speed Reducer Design       (7 vars, locally defined — not in heurilab)

Algorithms (16):
    Heurilab:  GA, DE, WOA, GWO, HHO, EO, SCA, PSO, TSA, RUN
    Local:     CAOpp, jSO, LSHADE, LAOA, FGO, OOA

Pattern: per (algo, problem) = one heurilab `run_experiment`.
Per algorithm, the 4 problems run in parallel (4 processes at a time).
"""

import os
import sys
import multiprocessing
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "CAO-Algorithm"))

from heurilab import run_experiment
from heurilab.core.benchmarks import BenchmarkSuite
from heurilab.algorithms.base import _Base
from heurilab.algorithms import GA, DE, WOA, GWO, HHO, EO, SCA, PSO, TSA, RUN
from heurilab.engineering.problems import (
    pressure_vessel, welded_beam, tension_compression_spring,
)

from cao.cao import CAO_pp
from jso_algo import jSO
from lshade_algo import LSHADE
from laoa_algo import LAOA
from fgo_algo import FGO
from octopus_algo import OOA


POP    = 30
ITERS  = 500
N_RUNS = 30
PENALTY = 1e10


# ─── Speed Reducer (not in heurilab) ───────────────────────────────────────
def speed_reducer(x):
    """Speed Reducer Design — 7 variables, 11 inequality constraints."""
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
    penalty = sum(PENALTY * gi ** 2 for gi in g if gi > 0)
    return f + penalty


def three_bar_truss(x):
    """Three-Bar Truss Design — 2 variables, 3 inequality constraints.
    Standard form: P = sigma = 2 kN/cm^2, L = 100 cm."""
    x1, x2 = x[0], x[1]
    L = 100.0
    P = 2.0
    sigma = 2.0
    if x1 <= 0 or x2 <= 0:
        return PENALTY
    f = (2.0 * np.sqrt(2.0) * x1 + x2) * L
    denom = np.sqrt(2.0) * x1 ** 2 + 2.0 * x1 * x2
    g = [
        (np.sqrt(2.0) * x1 + x2) / denom * P - sigma,
        x2 / denom * P - sigma,
        1.0 / (np.sqrt(2.0) * x2 + x1) * P - sigma,
    ]
    penalty = sum(PENALTY * gi ** 2 for gi in g if gi > 0)
    return f + penalty


def cantilever_beam(x):
    """Cantilever Beam Design — 5 variables, 1 inequality constraint."""
    x1, x2, x3, x4, x5 = x[0], x[1], x[2], x[3], x[4]
    f = 0.0624 * (x1 + x2 + x3 + x4 + x5)
    if min(x1, x2, x3, x4, x5) <= 0:
        return PENALTY
    g1 = 61.0 / x1 ** 3 + 37.0 / x2 ** 3 + 19.0 / x3 ** 3 + 7.0 / x4 ** 3 + 1.0 / x5 ** 3 - 1.0
    penalty = PENALTY * g1 ** 2 if g1 > 0 else 0.0
    return f + penalty


# ─── Problem registry ──────────────────────────────────────────────────────
ENG_PROBLEMS = [
    ("Pressure_Vessel", pressure_vessel, 4,
     [0.0625, 0.0625, 10.0, 10.0], [6.1875, 6.1875, 200.0, 200.0]),
    ("Welded_Beam", welded_beam, 4,
     [0.1, 0.1, 0.1, 0.1], [2.0, 10.0, 10.0, 2.0]),
    ("Spring", tension_compression_spring, 3,
     [0.05, 0.25, 2.0], [2.0, 1.3, 15.0]),
    ("Speed_Reducer", speed_reducer, 7,
     [2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0],
     [3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5]),
    ("Three_Bar_Truss", three_bar_truss, 2,
     [0.0, 0.0], [1.0, 1.0]),
    ("Cantilever_Beam", cantilever_beam, 5,
     [0.01, 0.01, 0.01, 0.01, 0.01], [100.0, 100.0, 100.0, 100.0, 100.0]),
]


# ─── CAO++ heurilab adapter ────────────────────────────────────────────────
class CAOpp(_Base):
    def optimize(self):
        lb = float(np.min(self.lb))
        ub = float(np.max(self.ub))
        seed = int(np.random.randint(0, 2 ** 31 - 1))
        best_fit, conv = CAO_pp(
            func=self.obj_func, lb=lb, ub=ub, dim=self.dim,
            n_agents=self.pop_size, max_iter=self.max_iter, seed=seed,
        )
        return np.full(self.dim, np.nan), best_fit, conv


ALGOS = [
    ("RUN",    RUN),
    ("jSO",    jSO),
    ("LSHADE", LSHADE),
    ("LAOA",   LAOA),
    ("FGO",    FGO),
    ("OOA",    OOA),
]


# ─── Single (algo, problem) job ────────────────────────────────────────────
def run_single(algo_name, algo_cls, prob_index):
    os.chdir(HERE)
    name, func, dim, lb, ub = ENG_PROBLEMS[prob_index]
    suite = BenchmarkSuite("Engineering")
    suite.add(name, func, lb, ub, dim=dim)
    run_experiment(
        algorithms=[(algo_name, algo_cls)],
        benchmark_suites=[suite],
        output_dir=f"experiments/Engineering_30_500/{algo_name}/{name}",
        pop_size=POP, max_iter=ITERS, dim=dim, n_runs=N_RUNS,
        run_engineering=False,
    )
    print(f"[Done] {algo_name} x {name}")


if __name__ == "__main__":
    # Run one problem at a time. Change PROBLEM_INDEX (0..5) and re-run.
    #   0 = Pressure_Vessel
    #   1 = Welded_Beam
    #   2 = Spring
    #   3 = Speed_Reducer
    #   4 = Three_Bar_Truss
    #   5 = Cantilever_Beam
    PROBLEM_INDEX = 5

    prob_name = ENG_PROBLEMS[PROBLEM_INDEX][0]
    print(f"\n=== Engineering: {prob_name} (all {len(ALGOS)} algos in parallel) ===")
    processes = []
    for algo_name, algo_cls in ALGOS:
        p = multiprocessing.Process(target=run_single, args=(algo_name, algo_cls, PROBLEM_INDEX))
        processes.append(p); p.start()
    for p in processes: p.join()
    print(f"=== {prob_name} done ===")
