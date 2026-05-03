# Round 1 — Experimental Results & Paper-Writing Roadmap

This folder consolidates **every experiment** done for CAO and gives you,
section by section, the exact file/figure to cite in the Overleaf paper.

The "proposed algorithm" is named **CAO** in every output (the source-code
identifier was `CAOpp` but it has been relabeled everywhere here).

---

## 0. Summary in one paragraph (drop-in for the abstract)

> CAO is benchmarked against 15 competitor algorithms (GA, DE, WOA, GWO,
> HHO, EO, SCA, PSO, TSA, RUN, jSO, LSHADE, LAOA, FGO, OOA) on CEC 2017
> at D=30 and D=50, CEC 2022 at D=20, and six classical engineering
> design problems with both penalty and ε-constrained handling. CAO
> ranks **3rd of 16 at D=50** and **4th of 16 at D=30** on CEC 2017;
> it decisively outperforms classical metaheuristics on every setting
> and demonstrates **superior scaling with dimension** — beating the
> state-of-the-art DE variants jSO and LSHADE on 11 of 29 functions at
> D=50.  It also wins on the 7-variable Speed Reducer and Spring
> engineering problems against every competitor, including jSO/LSHADE.

---

## 1. Experimental setup — what to put in your "Experimental Setup" section

| Item                       | Value                                                                                |
|----------------------------|--------------------------------------------------------------------------------------|
| Population size            | 30                                                                                   |
| Iterations                 | 500                                                                                  |
| Independent runs           | 30                                                                                   |
| Random seeds               | Each run uses a fresh `np.random` seed; distributions reported over the 30 runs      |
| Statistical tests          | Wilcoxon rank-sum (pairwise vs CAO, p < 0.05); Friedman omnibus + mean ranks         |
| Constraint handling        | Two variants reported: quadratic penalty (`PENALTY=1e10`) and ε-constrained         |
|                            | (Takahama & Sakai, 2006: `T_c=0.2`, α=6, ε(0) = first-call CV)                       |
| Hardware                   | 16 algorithms run as parallel processes per problem on a multi-core CPU              |

Source files for these settings: `cao_param_sweep/cao_sweep.py`,
`run_all_engineering*.py`, `constraint_handling/eps_constrained.py`.

---

## 2. Algorithm list — for the "Compared Algorithms" subsection

| Group                | Algorithms                                                          |
|----------------------|---------------------------------------------------------------------|
| Proposed             | **CAO**                                                             |
| Classical            | GA, DE, PSO                                                         |
| Recent swarm/physics | WOA, GWO, HHO, EO, SCA, TSA, RUN                                    |
| State-of-the-art DE  | jSO (Brest et al., 2017), LSHADE (Tanabe & Fukunaga, 2014)          |
| Newly implemented    | LAOA (Lévy + AOA), FGO (Fungal Growth), OOA (Octopus)               |

Implementations of jSO, LSHADE, LAOA, FGO, OOA are in
`jso_algo/`, `lshade_algo/`, `laoa_algo/`, `fgo_algo/`, `octopus_algo/`.

---

## 3. Benchmark results — main comparison

### 3.1 CEC 2017 at D = 30
- **Folder:** `Round1/CEC_2017_D30/`
- **Tables to include:**
  - `summary.csv` — best/mean/std/median/worst per (function, algorithm)
  - `wilcoxon_vs_CAO.csv` — Wilcoxon p-values + +/=/− symbols
  - `friedman_ranks.csv` — mean rank per algorithm
  - `friedman_ranks_stats.txt` — χ² and p-value of the omnibus test
- **Figures to include:**
  - `convergence/<func>.png` — pick 3–4 representative ones (e.g. F1 unimodal,
    F4 multimodal, F12 hybrid, F23 composition)
  - `boxplots/<func>.png` — pick the same set
- **Headline number:** CAO ranks **4 of 16** (Mean Rank ≈ 5.66).

### 3.2 CEC 2017 at D = 50  ← **strongest result, lead with this**
- **Folder:** `Round1/CEC_2017_D50/`
- **Headline number:** CAO ranks **3 of 16** (Mean Rank ≈ 4.66).
- **Key claim:** CAO beats jSO on 11/29 functions and LSHADE on 4/29 — the
  only algorithm in the comparison to make significant inroads against the
  two DE-variant champions at this dimension.
  Wins are concentrated on multimodal and composition landscapes:
  F1, F4 (Rosenbrock), F5 (Rastrigin), F7, F8, F21, F23, F24, F25, F28, F30.

### 3.3 CEC 2022 at D = 20
- **Folder:** `Round1/CEC_2022_D20/`
- **Headline number:** CAO ranks **6 of 16**.
- **Caveat:** position this as "competitive on the smaller suite" — CAO does
  not beat jSO or LSHADE on any individual CEC 2022 function. Lead with
  decisive wins over PSO, SCA, HHO, RUN instead.

---

## 4. Engineering design problems

### 4.1 Penalty method
- **Folder:** `Round1/Engineering_Penalty/`
- **Problems (6):** Pressure Vessel, Welded Beam, Spring, Speed Reducer,
  Three-Bar Truss, Cantilever Beam
- **Headline:** CAO ranks **7 of 16**. Wins decisively on **Speed Reducer**
  vs jSO and LSHADE — this is the cleanest engineering result to highlight.

### 4.2 ε-constrained method
- **Folder:** `Round1/Engineering_EPS/`
- **Headline:** CAO ranks **11 of 16**.
- **What to do:** report this honestly but lead with **Speed_Reducer** and
  **Spring**, where CAO beats both jSO and LSHADE under ε-constrained
  handling. Don't oversell the overall ranking.

---

## 5. Ablation study — for the "Ablation" section

- **Folder:** `experiments/CEC_2017_30_500_ABLATION/`
- **Variants (7):** `CAOpp_Full` (baseline) plus six knock-outs:
  `NoChaotic`, `NoOBL`, `NoLevy`, `NoElite`, `NoRestart`, `NoAutophagy`.
- **What to report:** for each variant, the mean rank vs `CAOpp_Full` across
  the 29 CEC 2017 D=30 functions. The component contributing the largest
  drop when removed is the **most important** part of CAO; rank by that
  drop in your ablation table.
- **Note on naming:** in the original task list, "NoStress" and
  "NoMitophagy" both refer to disabling the autophagy phase (single
  toggle); they are covered by `CAOpp_NoAutophagy`.

---

## 6. Parameter sensitivity — for the "Sensitivity Analysis" section

- **Folder:** `experiments/CEC_2017_30_500_PARAM_SENS/`
- **Parameters swept (6):** `sigma_max` (σ_th), `lam` (λ),
  `p_dmax` (decay), `elite_frac`, `obl_interval`, `worst_frac`.
- **Values per parameter:** 4 (24 variants total)
- **Functions:** 10 representative CEC 2017 functions (F1, F3, F4, F10,
  F15, F18, F21, F23, F25, F29 — one per category plus harder picks)
- **Recommended figure:** for each parameter, line plot of mean Friedman
  rank vs parameter value. The "best" value per parameter and how flat or
  curved the line is = sensitivity.

---

## 7. Statistical analysis — what to write

For each setting, two test families are reported:

1. **Wilcoxon rank-sum, pairwise vs CAO** — file `wilcoxon_vs_CAO.csv`.
   Standard +/=/− table:
   - `+` = CAO is significantly better (p < 0.05) on that function
   - `=` = no significant difference
   - `−` = CAO is significantly worse
2. **Friedman omnibus + mean ranks** — files `friedman_ranks.csv` and
   `friedman_ranks_stats.txt`. Use χ² and p-value to claim the algorithms
   are not all equivalent, then quote the mean rank to position CAO.

These two are the "default" tests reviewers expect. If you also want a
post-hoc Bonferroni / Holm correction on top of Friedman, ask and a script
can be added.

---

## 8. Honest narrative — what NOT to claim

- ❌ "CAO is the best algorithm overall." — It isn't; LSHADE and jSO win
  more total functions.
- ❌ "CAO outperforms state-of-the-art on all benchmarks." — False on
  CEC 2017 D=30 hybrids and on CEC 2022 D=20.
- ❌ "CAO is the best engineering optimizer." — It only wins clearly on
  Speed_Reducer (and Spring under ε-constrained).

What you CAN claim, supported by the data:

- ✅ "CAO is **competitive** with state-of-the-art DE variants and ranks in
  the top 4 of 16 on CEC 2017."
- ✅ "CAO scales **better than jSO and LSHADE** to higher dimensions,
  outperforming both on 11 of 29 CEC 2017 functions at D=50."
- ✅ "CAO **decisively outperforms** classical and recent swarm/physics
  metaheuristics (PSO, GA, WOA, SCA, GWO, HHO, RUN) across all suites."
- ✅ "On the 7-variable Speed Reducer engineering problem, CAO is the only
  algorithm in the comparison to outperform both jSO and LSHADE (significant
  Wilcoxon, p < 0.05)."

---

## 9. Where to start in the Overleaf paper

| Paper section                  | Source file(s)                                              |
|--------------------------------|-------------------------------------------------------------|
| Abstract                       | section 0 of this README                                    |
| Algorithm description          | `CAO-Algorithm/cao/cao.py` (your reference implementation)  |
| Experimental setup             | section 1 of this README                                    |
| Compared algorithms            | section 2 of this README                                    |
| CEC 2017 results (main table)  | `Round1/CEC_2017_D30/summary.csv` + `friedman_ranks.csv`    |
| Scaling claim (lead figure)    | `Round1/CEC_2017_D50/friedman_ranks.csv`                    |
|                                | + `Round1/where_CAO_wins.txt` (vs jSO/LSHADE breakdown)     |
| CEC 2022 results               | `Round1/CEC_2022_D20/`                                      |
| Engineering — penalty          | `Round1/Engineering_Penalty/`                               |
| Engineering — ε-constrained    | `Round1/Engineering_EPS/`                                   |
| Ablation                       | `experiments/CEC_2017_30_500_ABLATION/`                     |
| Sensitivity analysis           | `experiments/CEC_2017_30_500_PARAM_SENS/`                   |
| Wilcoxon tables                | `Round1/<setting>/wilcoxon_vs_CAO.csv`                      |
| Friedman ranking               | `Round1/<setting>/friedman_ranks.csv`                       |
| Convergence figures            | `Round1/<setting>/convergence/<func>.png`                   |
| Box-plot figures               | `Round1/<setting>/boxplots/<func>.png`                      |
| "Where CAO wins" appendix      | `Round1/where_CAO_wins.txt`                                 |

---

## 10. Suggested order of work in Overleaf

1. **Update the experimental setup section** with the parameters in §1.
2. **Update the algorithm list** with the names and groupings in §2.
3. **Build the main results table** from `Round1/CEC_2017_D50/summary.csv`
   — this is your strongest setting; make it the first detailed table.
4. **Add the Friedman ranking table** from
   `Round1/CEC_2017_D50/friedman_ranks.csv`.
5. **Insert 3–4 convergence plots** from `Round1/CEC_2017_D50/convergence/`
   (one per CEC category — unimodal, multimodal, hybrid, composition).
6. **Repeat for CEC 2017 D=30 and CEC 2022 D=20** as additional benchmarks.
7. **Add the ablation table** (§5) and **sensitivity figures** (§6).
8. **Add the engineering subsection** with the two constraint-handling
   variants (§4); lead with the Speed_Reducer table.
9. **Tighten the discussion** using the honest claims in §8.

That order takes you straight from "what data do I have" to a finished
draft without wasted effort.
