import os
import sys
import multiprocessing

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from heurilab import run_experiment
from heurilab.core.benchmarks import BenchmarkSuite
from heurilab.core.cec2017 import CEC2017_FUNCTIONS
from lshade_algo import LSHADE

POP    = 30
ITERS  = 500
N_RUNS = 30

ALGOS = [("LSHADE", LSHADE)]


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
    dim = 50
    for algo_name, algo_cls in ALGOS:
        print(f"\n=== {algo_name} D={dim} ===")
        processes = []
        for idx in range(20, 29):
            p = multiprocessing.Process(target=run_single, args=(algo_name, algo_cls, idx, dim))
            processes.append(p); p.start()
        for p in processes: p.join()
        print(f"=== {algo_name} D={dim} done ===")
    print("\nAll LSHADE CEC2017 D=30 (first 10) done!")
