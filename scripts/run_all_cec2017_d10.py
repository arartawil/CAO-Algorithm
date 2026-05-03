"""
Run ALL 16 algorithms (CAO + 15 competitors) on CEC 2017 at D=10.

Per algorithm: spawns N=10 parallel processes (one per function in the
current batch), then joins before moving on to the next algorithm.

Adjust `INDEX_START`/`INDEX_END` to do the next batches:
    first 10 funcs:  range(0, 10)
    next 10 funcs:   range(10, 20)
    last 9 funcs:    range(20, 29)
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
from heurilab.core.cec2017 import CEC2017_FUNCTIONS
from heurilab.algorithms.base import _Base
from heurilab.algorithms import GA, DE, WOA, GWO, HHO, EO, SCA, PSO, TSA, RUN

from cao.cao import CAO_pp
from jso_algo import jSO
from lshade_algo import LSHADE
from laoa_algo import LAOA
from fgo_algo import FGO
from octopus_algo import OOA


POP    = 30
ITERS  = 500
N_RUNS = 30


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
   
    ("TSA",    TSA),
    ("RUN",    RUN),
    ("jSO",    jSO),
    ("LSHADE", LSHADE),
    ("LAOA",   LAOA),
    ("FGO",    FGO),
    ("OOA",    OOA),
]


def get_cec2017_functions(dim=30):
    out = []
    for name, func, lb, ub, _default_dim in CEC2017_FUNCTIONS:
        bias = int(name.split("_F")[1].split("_")[0]) * 100
        out.append((name, func, lb, ub, bias))
    return out


def run_single(algo_name, algo_cls, index, dim):
    os.chdir(HERE)
    functions = get_cec2017_functions(dim=dim)
    name, func, lb, ub, bias = functions[index]
    safe_name = name.replace(":", "").replace("  ", " ").strip()
    suite = BenchmarkSuite(f"CEC2017_D{dim}")
    suite.add(safe_name, func, lb, ub, dim=dim)
    run_experiment(
        algorithms=[(algo_name, algo_cls)],
        benchmark_suites=[suite],
        output_dir=f"experiments/CEC_2017_30_500/{algo_name}_CEC2017_D{dim}/{safe_name}",
        pop_size=POP, max_iter=ITERS, dim=dim, n_runs=N_RUNS,
        run_engineering=False,
    )
    print(f"[Done] {algo_name} x {safe_name} D={dim}")


if __name__ == "__main__":
    dim = 10
    INDEX_START = 20
    INDEX_END   = 29   # bump to (10, 20) and (20, 29) for later batches

    for algo_name, algo_cls in ALGOS:
        print(f"\n=== {algo_name} D={dim} (idx {INDEX_START}-{INDEX_END-1}) ===")
        processes = []
        for idx in range(INDEX_START, INDEX_END):
            p = multiprocessing.Process(target=run_single, args=(algo_name, algo_cls, idx, dim))
            processes.append(p); p.start()
        for p in processes: p.join()
        print(f"=== {algo_name} D={dim} done ===")
    print(f"\nAll {len(ALGOS)} algorithms x CEC2017 D={dim} (idx {INDEX_START}-{INDEX_END-1}) done!")
