import os
import sys
import multiprocessing
import numpy as np

# --- Make local CAO++ importable -------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "CAO-Algorithm"))
from cao.cao import CAO_pp

# --- HeuriLab infrastructure -----------------------------------------------
from heurilab import run_experiment
from heurilab.core.benchmarks import BenchmarkSuite
from heurilab.core.cec2017 import CEC2017_FUNCTIONS
from heurilab.algorithms.base import _Base


# ---------------------------------------------------------------------------
#  Experiment configuration
# ---------------------------------------------------------------------------
POP    = 30
ITERS  = 500
N_RUNS = 30


# ---------------------------------------------------------------------------
#  CAO++ wrapped as a heurilab-compatible algorithm class
# ---------------------------------------------------------------------------
class CAOpp(_Base):
    def optimize(self):
        lb = float(np.min(self.lb))
        ub = float(np.max(self.ub))
        seed = int(np.random.randint(0, 2**31 - 1))
        best_fit, conv = CAO_pp(
            func=self.obj_func,
            lb=lb, ub=ub,
            dim=self.dim,
            n_agents=self.pop_size,
            max_iter=self.max_iter,
            seed=seed,
        )
        best_sol = np.full(self.dim, np.nan)
        return best_sol, best_fit, conv


ALGOS = [("CAOpp", CAOpp)]


# ---------------------------------------------------------------------------
#  CEC 2017 function loader (matches the CEC 2022 helper signature)
# ---------------------------------------------------------------------------
def get_cec2017_functions(dim=30):
    out = []
    for name, func, lb, ub, _default_dim in CEC2017_FUNCTIONS:
        bias = int(name.split("_F")[1].split("_")[0]) * 100
        out.append((name, func, lb, ub, bias))
    return out


# ---------------------------------------------------------------------------
#  Single (algo, function, dim) job — one per process
# ---------------------------------------------------------------------------
def run_single(algo_name, algo_cls, index, dim):
    os.chdir(HERE)  # make sure all subprocesses write under CAO/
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
    dim = 100
    for algo_name, algo_cls in ALGOS:
        print(f"\n=== {algo_name} D={dim} ===")
        processes = []
        for idx in range(20, 29):
            p = multiprocessing.Process(target=run_single, args=(algo_name, algo_cls, idx, dim))
            processes.append(p); p.start()
        for p in processes: p.join()
        print(f"=== {algo_name} D={dim} done ===")
    print("\nAll CEC2017 D=50 (first 10) done!")
