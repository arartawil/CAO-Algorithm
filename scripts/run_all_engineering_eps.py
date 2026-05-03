"""
Engineering design problems with ε-constrained constraint handling.

Same 16 algorithms × 6 problems as `run_all_engineering.py`, but every
candidate solution is scored through `EpsConstrained` (Takahama & Sakai,
2006) instead of a fixed-penalty surrogate. Output goes to a separate
folder so penalty-method results are not overwritten.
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

from cao.cao import CAO_pp
from jso_algo import jSO
from lshade_algo import LSHADE
from laoa_algo import LAOA
from fgo_algo import FGO
from octopus_algo import OOA
from constraint_handling import EpsConstrained, ENG_PROBLEMS_EPS


POP    = 30
ITERS  = 500
N_RUNS = 30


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
    ("CAOpp",  CAOpp),
    ("GA",     GA),
    ("DE",     DE),
    ("WOA",    WOA),
    ("GWO",    GWO),
    ("HHO",    HHO),
    ("EO",     EO),
    ("SCA",    SCA),
    ("PSO",    PSO),
    ("TSA",    TSA),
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
    name, problem_split, dim, lb, ub = ENG_PROBLEMS_EPS[prob_index]

    # NB: a fresh EpsConstrained is built per `run_experiment`, but its
    # internal counter is also reset between runs by heurilab because each
    # `optimize()` call gets a fresh algo instance — the obj_func itself
    # is shared though, so we reset it inside the suite's lambda.
    eps_wrap = EpsConstrained(problem_split, pop_size=POP, max_iter=ITERS)

    def objective(x):
        return eps_wrap(x)
    # Heurilab triggers `optimize()` per run; we want ε-counter to reset
    # at the start of every run. We do that by wrapping algo_cls below.

    class _ResetAlgo(algo_cls):
        def optimize(self):
            eps_wrap.reset()
            return super().optimize()

    suite = BenchmarkSuite("Engineering_eps")
    suite.add(name, objective, lb, ub, dim=dim)

    run_experiment(
        algorithms=[(algo_name, _ResetAlgo)],
        benchmark_suites=[suite],
        output_dir=f"experiments/Engineering_30_500_EPS/{algo_name}/{name}",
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

    prob_name = ENG_PROBLEMS_EPS[PROBLEM_INDEX][0]
    print(f"\n=== ε-constrained Engineering: {prob_name} (all {len(ALGOS)} algos in parallel) ===")
    processes = []
    for algo_name, algo_cls in ALGOS:
        p = multiprocessing.Process(target=run_single, args=(algo_name, algo_cls, PROBLEM_INDEX))
        processes.append(p); p.start()
    for p in processes: p.join()
    print(f"=== {prob_name} done ===")
