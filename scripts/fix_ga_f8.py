"""Fill the missing GA × F8_Hybrid_3 result for CEC 2022 D=20."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "c:/Users/ROG SRTIX/Desktop/pkg/Phage Lifecycle")

from cec2022 import get_cec2022_functions

from heurilab import run_experiment
from heurilab.core.benchmarks import BenchmarkSuite
from heurilab.algorithms import GA


if __name__ == "__main__":
    POP, ITERS, N_RUNS, DIM = 30, 500, 30, 20
    F8_INDEX = 7  # 0-based: F1, F2, F3, F4, F5, F6, F7, F8 -> index 7

    os.chdir(HERE)
    functions = get_cec2022_functions(dim=DIM)
    name, func, lb, ub, _bias = functions[F8_INDEX]
    safe_name = name.replace(":", "").replace("  ", " ").strip()

    suite = BenchmarkSuite(f"CEC2022_D{DIM}")
    suite.add(safe_name, func, lb, ub, dim=DIM)

    run_experiment(
        algorithms=[("GA", GA)],
        benchmark_suites=[suite],
        output_dir=f"experiments/CEC_2022_30_500/GA_CEC2022_D{DIM}/{safe_name}",
        pop_size=POP, max_iter=ITERS, dim=DIM, n_runs=N_RUNS,
        run_engineering=False,
    )
    print(f"[Done] GA x {safe_name} D={DIM}")
