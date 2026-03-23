# CAO++ — Cell Autophagy Optimization Algorithm

A novel bio-inspired metaheuristic optimization algorithm based on the biological process of **cellular autophagy** — the mechanism by which cells degrade and recycle damaged or dysfunctional components to maintain homeostasis under stress. CAO++ translates this self-cleaning and renewal behavior into a population-based optimizer with adaptive stress thresholds, selective degradation, and elite-guided recycling phases.

The algorithm features **chaotic initialization** with opposition-based learning for diverse initial coverage, an **adaptive autophagy trigger** that activates degradation only when a cell's stress exceeds a dynamic threshold, and **Lévy-flight perturbation** combined with elite guidance for balanced exploration and exploitation. A stagnation-detection mechanism restarts the worst agents when progress stalls, preventing premature convergence on complex multimodal landscapes.

## Repository Structure

```
CAO-Algorithm/
├── README.md
├── requirements.txt
├── LICENSE
├── cao/
│   ├── __init__.py
│   └── cao.py              ← CAO++ algorithm implementation
├── benchmark/
│   ├── __init__.py
│   ├── cec2017.py           ← CEC2017 benchmark loader (F1-F29)
│   └── run_benchmark.py     ← Run CAO++ on CEC2017, output to CSV
└── results/
    └── .gitkeep
```

## Installation

```bash
git clone https://github.com/<your-username>/CAO-Algorithm.git
cd CAO-Algorithm
pip install -r requirements.txt
```

## Quick Start

### Use CAO++ in your own code

```python
import numpy as np
from cao import CAO_pp

# Define an objective function
def sphere(x):
    return np.sum(x ** 2)

best_fitness, convergence = CAO_pp(
    func=sphere,
    lb=-100.0,
    ub=100.0,
    dim=30,
    n_agents=30,
    max_iter=500,
    seed=42,
)

print(f"Best fitness: {best_fitness:.6e}")
```

### Run CEC2017 Benchmark

```bash
# Default: dim=30, 30 agents, 500 iterations, 30 runs
python -m benchmark.run_benchmark

# Custom: dim=10, 15 runs
python -m benchmark.run_benchmark --dim 10 --runs 15

# Full options
python -m benchmark.run_benchmark --dim 30 --agents 30 --iter 500 --runs 30 --out results/
```

Results are saved to the `results/` directory:
- `cao_results_dim{D}.csv` — summary statistics (Best, Mean, Std, Worst, Median)
- `cao_raw_runs_dim{D}.csv` — per-run fitness values
- `cao_convergence_dim{D}.csv` — average convergence data per function

## Algorithm Parameters

| Parameter    | Default | Description                          |
|-------------|---------|--------------------------------------|
| `n_agents`  | 30      | Population size                      |
| `max_iter`  | 500     | Maximum iterations                   |
| `lb`, `ub`  | ±100    | Search space bounds                  |
| `seed`      | 42      | Random seed for reproducibility      |

## Citation

If you use CAO++ in your research, please cite:

```bibtex
@article{cao_algorithm_2025,
  author  = {Author et al.},
  title   = {Cell Autophagy Optimization Algorithm (CAO): A Novel Bio-Inspired
             Metaheuristic Based on Cellular Self-Degradation and Recycling},
  journal = {Journal Name},
  year    = {2025},
  note    = {Under review}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
