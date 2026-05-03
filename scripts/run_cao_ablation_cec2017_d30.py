"""
CAO++ Ablation Study — CEC 2017 (D = 30).

Runs the full CAO++ alongside six knock-out variants on every CEC 2017
function, so each mechanism's contribution can be quantified.

Variants
--------
  CAOpp_Full         : baseline (all mechanisms on)
  CAOpp_NoChaotic    : uniform random init instead of tent-map chaotic init
  CAOpp_NoOBL        : Opposition-Based Learning disabled (initial + periodic)
  CAOpp_NoLevy       : Lévy-flight perturbation disabled in both phases
  CAOpp_NoElite      : elite-guided recycling term removed from autophagy
  CAOpp_NoRestart    : stagnation-triggered restart disabled
  CAOpp_NoAutophagy  : adaptive stress threshold off (always normal metabolism)
"""

import os
import sys
import multiprocessing

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from heurilab import run_experiment
from heurilab.core.benchmarks import BenchmarkSuite
from heurilab.core.cec2017 import CEC2017_FUNCTIONS
from cao_ablation import ABLATION_VARIANTS


POP    = 30
ITERS  = 500
N_RUNS = 30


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
        output_dir=f"experiments/CEC_2017_30_500_ABLATION/{algo_name}_CEC2017_D{dim}/{safe_name}",
        pop_size=POP, max_iter=ITERS, dim=dim, n_runs=N_RUNS,
        run_engineering=False,
    )
    print(f"[Done] {algo_name} x {safe_name} D={dim}")


if __name__ == "__main__":
    dim = 30
    for algo_name, algo_cls in ABLATION_VARIANTS:
        print(f"\n=== {algo_name} D={dim} ===")
        processes = []
        for idx in range(20, 29):  # first 10 functions per launch — bump in batches
            p = multiprocessing.Process(target=run_single, args=(algo_name, algo_cls, idx, dim))
            processes.append(p); p.start()
        for p in processes: p.join()
        print(f"=== {algo_name} D={dim} done ===")
    print("\nAll CAO++ ablation variants — CEC2017 D=30 (first 10) done!")
