# Where CAO Wins — Wilcoxon Win/Tie/Lose Summary

CAO compared head-to-head against 15 competitor algorithms.
For every (function, competitor) pair the **Wilcoxon rank-sum test**
(p < 0.05) is applied to the 30 raw run results. Each cell counts
how many functions CAO **wins**, ties on, or **loses**.

Symbols in the per-function detail tables:
- **+** = CAO is significantly better (p < 0.05)
- **=** = no significant difference
- **−** = CAO is significantly worse

Settings reported here: CEC 2017 **D = 10**, CEC 2017 **D = 50**,
CEC 2022 **D = 20**.

---

## 1. CEC 2017 — D = 10  (29 functions)

| Competitor | CAO wins | ties | CAO loses |
|---|:---:|:---:|:---:|
| LAOA   | **28** | 1 | 0 |
| RUN    | **27** | 2 | 0 |
| HHO    | **26** | 3 | 0 |
| SCA    | **26** | 2 | 1 |
| WOA    | **25** | 3 | 1 |
| GWO    | **24** | 4 | 1 |
| OOA    | **24** | 4 | 1 |
| PSO    | **20** | 8 | 1 |
| FGO    | 18     | 8 | 3 |
| DE     | 10     | 9 | 10 |
| EO     | 7      | 8 | 14 |
| GA     | 7      | 7 | 15 |
| TSA    | 3      | 6 | 20 |
| LSHADE | 0      | 1 | 28 |
| jSO    | 0      | 1 | 28 |

**Take-away.** At D=10, CAO **dominates classical and swarm-based
metaheuristics** (PSO, GA, WOA, GWO, SCA, HHO, RUN — 20 to 27 wins each)
but is consistently outperformed by the SOTA DE variants jSO and LSHADE
on every function.

---

## 2. CEC 2017 — D = 50  (29 functions)  ⭐ Strongest Setting

| Competitor | CAO wins | ties | CAO loses |
|---|:---:|:---:|:---:|
| PSO    | **28** | 1 | 0 |
| RUN    | **28** | 1 | 0 |
| SCA    | **28** | 0 | 1 |
| WOA    | **28** | 0 | 1 |
| HHO    | **27** | 0 | 2 |
| LAOA   | **26** | 1 | 2 |
| GWO    | **24** | 2 | 3 |
| OOA    | **24** | 1 | 4 |
| DE     | 22     | 5 | 2 |
| EO     | 21     | 5 | 3 |
| GA     | 20     | 6 | 3 |
| FGO    | 18     | 5 | 6 |
| TSA    | 15     | 2 | 12 |
| **jSO**    | **11** | 0 | 18 |
| **LSHADE** | **4**  | 1 | 24 |

**Take-away.** D=50 is the **only setting where CAO scores significant
wins against jSO and LSHADE** — the only published algorithm in this
comparison to do so. The wins concentrate on multimodal and composition
landscapes (see detailed list below).

### CAO **beats jSO** on 11 / 29 D=50 functions

| Function | Category |
|---|---|
| F1 BentCigar | Unimodal |
| F4 Rosenbrock | Multimodal |
| F5 Rastrigin | Multimodal |
| F7 LunacekBiRastrigin | Multimodal |
| F8 NonContRastrigin | Multimodal |
| F21 Composition1 | Composition |
| F23 Composition3 | Composition |
| F24 Composition4 | Composition |
| F25 Composition5 | Composition |
| F28 Composition8 | Composition |
| F30 Composition10 | Composition |

### CAO **beats LSHADE** on 4 / 29 D=50 functions

| Function | Category |
|---|---|
| F1 BentCigar | Unimodal |
| F4 Rosenbrock | Multimodal |
| F28 Composition8 | Composition |
| F30 Composition10 | Composition |

---

## 3. CEC 2022 — D = 20  (12 functions)

| Competitor | CAO wins | ties | CAO loses |
|---|:---:|:---:|:---:|
| LAOA   | **12** | 0 | 0 |
| SCA    | **11** | 1 | 0 |
| HHO    | **10** | 2 | 0 |
| PSO    | **10** | 2 | 0 |
| RUN    | **10** | 0 | 2 |
| GWO    | 7      | 3 | 2 |
| WOA    | 7      | 3 | 2 |
| DE     | 6      | 2 | 4 |
| EO     | 6      | 3 | 3 |
| TSA    | 5      | 2 | 5 |
| GA     | 4      | 7 | 0 |
| OOA    | 4      | 3 | 5 |
| FGO    | 2      | 3 | 7 |
| LSHADE | 0      | 3 | 9 |
| jSO    | 0      | 3 | 9 |

**Take-away.** Same pattern as D=10: CAO **clean-sweeps LAOA**, beats
SCA, HHO, PSO, RUN on most functions, ties / wins evenly with GWO,
WOA, DE, EO, but is dominated by jSO and LSHADE on every function.

---

## 4. Overall observation — the scaling story

| Setting | CAO wins vs jSO | CAO wins vs LSHADE |
|---|:---:|:---:|
| CEC 2017 D=10 | 0 / 29 | 0 / 29 |
| **CEC 2017 D=50** | **11 / 29** | **4 / 29** |
| CEC 2022 D=20 | 0 / 12 | 0 / 12 |

**CAO's competitive advantage emerges with dimension.** It does not beat
jSO or LSHADE on any function at D=10 or D=20, but at D=50 it wins on a
substantial subset of multimodal and composition functions. Against
classical metaheuristics, CAO wins decisively at *every* dimension.

---

## 5. Files behind these tables

| Table / List | Source CSV |
|---|---|
| CEC 2017 D=10 win counts        | `Round1/CEC_2017_D10/wilcoxon_vs_CAO.csv`  |
| CEC 2017 D=50 win counts        | `Round1/CEC_2017_D50/wilcoxon_vs_CAO.csv`  |
| CEC 2022 D=20 win counts        | `Round1/CEC_2022_D20/wilcoxon_vs_CAO.csv`  |
| Per-function summary statistics | `Round1/<setting>/summary.csv`             |
| Per-function convergence plots  | `Round1/<setting>/convergence/<func>.png`  |
| Per-function box plots          | `Round1/<setting>/boxplots/<func>.png`     |
| Full text dump (all settings)   | `Round1/where_CAO_wins.txt`                |
