"""
CAO++ Parameter Sensitivity Experiment — CEC 2017 (D = 30).

For each of six hyperparameters (σ_th, λ, decay, elite, OBL cycle, worst%)
the value is varied across a small grid while the other five are held at
their CAO++ defaults. One heurilab `run_experiment` is launched per
(variant, function) pair, in parallel across functions per variant.
"""

import os
import sys
import multiprocessing

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from heurilab import run_experiment
from heurilab.core.benchmarks import BenchmarkSuite
from heurilab.core.cec2017 import CEC2017_FUNCTIONS
from cao_param_sweep import SWEEP_VARIANTS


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
        output_dir=f"experiments/CEC_2017_30_500_PARAM_SENS/{algo_name}_CEC2017_D{dim}/{safe_name}",
        pop_size=POP, max_iter=ITERS, dim=dim, n_runs=N_RUNS,
        run_engineering=False,
    )
    print(f"[Done] {algo_name} x {safe_name} D={dim}")


if __name__ == "__main__":
    dim = 30
    # Representative 10 CEC 2017 functions (one per category, plus harder picks)
    #   F1  (idx 0)  — Unimodal:           baseline convergence
    #   F3  (idx 1)  — Unimodal:           shifted/rotated difficulty
    #   F4  (idx 2)  — Multimodal simple:  basic multimodal
    #   F10 (idx 8)  — Multimodal:         shifted Schwefel, many local optima
    #   F15 (idx 13) — Multimodal/Hybrid:  highly complex landscape
    #   F18 (idx 16) — Hybrid:             mixed properties
    #   F21 (idx 19) — Composition:        multi-landscape
    #   F23 (idx 21) — Composition:        harder composition
    #   F25 (idx 23) — Composition:        complex composition
    #   F29 (idx 27) — Composition:        most complex
    function_indices = [0, 1, 2, 8, 13, 16, 19, 21, 23, 27]

    for algo_name, algo_cls in SWEEP_VARIANTS:
        print(f"\n=== {algo_name} D={dim} ===")
        processes = []
        for idx in function_indices:
            p = multiprocessing.Process(target=run_single, args=(algo_name, algo_cls, idx, dim))
            processes.append(p); p.start()
        for p in processes: p.join()
        print(f"=== {algo_name} D={dim} done ===")
    print(f"\nAll {len(SWEEP_VARIANTS)} CAO++ sweep variants — CEC2017 D=30 done!")
