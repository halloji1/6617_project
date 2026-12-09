# Isospectral Gradient Flows for Graph Isomorphism

**Machine Learning and High-Dimensional Data Mining — Project 1 (Model A)**  
Team 34 · December 2026

| Author | UNI |
|---|---|
| Ji Wang | `jw4809` |
| Lechen Gong | `lg3438` |
| Yueqian Guo | `vg2586` |

The final report is [`6617_Team34_Final_Project.pdf`](6617_Team34_Final_Project.pdf). It contains the full proofs, experimental analysis and reproducibility appendix. This README summarizes the method and results, explains the repository layout and gives the commands that reproduce the reported numbers.

## Contents

1. [Overview](#1-overview)
2. [Quick start](#2-quick-start)
3. [Method](#3-method)
4. [Results](#4-results)
5. [Reproducing the report](#5-reproducing-the-report)
6. [Repository structure](#6-repository-structure)
7. [Limitations](#7-limitations)
8. [Author contributions](#8-author-contributions)
9. [References](#9-references)

## 1. Overview

We study whether a conditional flow on the special orthogonal group $SO(n)$ can generate valid graph correspondences. Graph isomorphism serves as a controlled benchmark: on small graphs every valid answer can be enumerated, so a sampler can be compared against a known conditional distribution.

We train the course's Model A. It regresses skew-symmetric generators built from a learned double bracket plus a skew residual, and recovers discrete permutations by linear assignment. The project answers the three course questions:

| Question | Answer in brief | Report |
|---|---|---|
| **Q1. Expressivity:** when can a double-bracket field realize a probability path? | The double bracket spans the full tangent space of the isospectral orbit, so smooth, strictly positive density paths are representable. On the lifted group, repeated eigenvalues and the sign symmetry of the lift restrict a pure bracket; the skew residual removes the rank restriction in practice. | §4–5 |
| **Q2. Stochastic concentration:** can orthogonal dynamics concentrate near permutations? | An orthogonal Langevin process has a low-temperature equilibrium that is uniform over valid permutations after decoding. At a finite budget, Langevin refinement mainly removes invalid output mass. | §6–8 |
| **Q3. Integration:** how can these dynamics be integrated efficiently? | Exponential, Cayley and full Givens updates keep orthogonality at machine precision and converge at first order. Cayley is the cheapest dense update and cuts end-to-end batch time by about 24%. | §9 |

**Headline numbers** (512 six-node test pairs, three training seeds):

- Model A alone: **29.49%** valid outputs.
- Model A followed by 200 steps of energy descent: **84.31%**. The same descent from a Haar-random start gives 37.50%.
- A perturbed Hungarian start with the same descent: **97.72%**.
- With matched features and training budgets, the hybrid double-bracket model beats direct flow matching after refinement on both splits: +4.75 and +3.65 points.
- On the multi-solution benchmark, Langevin refinement reduces total variation from **0.689 to 0.121**.

## 2. Quick start

Python 3.12 and a CPU are sufficient. No external dataset is needed, because all graphs are generated synthetically.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py          # four-node smoke test of training and sampling
python -m pytest -q     # 63 tests
```

`main.py` checks that the pipeline runs end to end. It does not reproduce the six-node results; for those, see [Section 5](#5-reproducing-the-report).

## 3. Method

### 3.1 Signed lifts and the training path

Let $A$ and $B$ be the adjacency matrices of two simple graphs on $n$ vertices, and let $c=(A,B)$. A permutation $P$ is a valid correspondence when $B=PAP^\top$. A continuous orthogonal path cannot change the determinant. We therefore work on $SO(n)$ and replace $P$ by its signed lift:

$$
\widetilde P=P\,\mathrm{diag}(\det P,1,\ldots,1),\qquad Q_0\sim\mathrm{Haar}(SO(n)),
$$

$$
\Omega^\star=\log(Q_0^\top\widetilde P),\qquad Q_t=Q_0\exp(t\Omega^\star).
$$

`geometry.py` draws $Q_0$ by a sign-corrected QR factorization. It computes a real skew-symmetric logarithm and checks skew-symmetry and reconstruction numerically.

### 3.2 Model A

With a fixed diagonal spectrum $\Lambda$ and $X_t=Q_t\Lambda Q_t^\top$, the network predicts

$$
\Omega_\theta(Q_t,c,t)=\bigl[Q_t^\top N_\theta(X_t,c,t)\,Q_t,\ \Lambda\bigr]+R_\theta(Q_t,c,t),
$$

where $N_\theta$ is a symmetrized MLP output and $R_\theta$ a skew-symmetrized one. Training minimizes

$$
\mathcal L(\theta)=\mathbb E\,\tfrac{1}{n^2}\,\|\Omega_\theta(Q_t,c,t)-\Omega^\star\|_F^2,\qquad t\sim U[0,1].
$$

**Graph conditioning** (`features.py`). Each node has the descriptors $F(A)=[d,\,Ad,\,A^2d]$ with $d=A\mathbf 1$. The structural cost $C$ compares the descriptors of the two graphs, standardized by training-set standard deviations. An optional state feature is $D=B-MAM^\top$ with $M=Q\odot Q$. A compatibility mask admits only node pairs with identical integer descriptors, and it keeps every valid correspondence.

**Inference.** We draw a fresh Haar start and integrate $\dot Q=Q\,\Omega_\theta$ in 20 steps. Refinement is optional. Linear assignment on $|Q|$ (SciPy's `linear_sum_assignment`) then recovers a permutation $\widehat P$, and we check $B=\widehat PA\widehat P^\top$.

### 3.3 Energy refinement and orthogonal Langevin dynamics

With $M(Q)=Q\odot Q$, the normalized energy (`energy.py`) is

$$
E_c(Q)=\frac{\|B-M(Q)AM(Q)^\top\|_F^2}{n^2}+\beta\Bigl(1-\frac1n\sum_{i,j}Q_{ij}^4\Bigr),\qquad\beta>0 .
$$

Its zero set is exactly the set of valid signed lifts in $SO(n)$. With the body-frame gradient $G(Q)=\mathrm{skew}(Q^\top\nabla E_c(Q))$, the refinement step is

$$
Q_{k+1}=Q_k\exp\bigl(-hG(Q_k)+\sqrt{2T_kh}\,Z_k\bigr),
$$

where $Z_k$ is a standard Gaussian in the skew-symmetric basis. Setting $T_k=0$ gives deterministic descent; the annealed schedule ends at $T/100$. The report proves that the continuous-time Langevin equilibrium is uniform over valid permutations after decoding as $T\to0$.

### 3.4 Integrators

`integrators.py` implements explicit Euler, exponential Euler, Cayley and Givens splitting. The Cayley update $Q(I-\tfrac h2\Omega)^{-1}(I+\tfrac h2\Omega)$ is evaluated with a linear solve. Givens splitting can keep all entries of the generator or only the top-$k$.

## 4. Results

The default setup for the tables below is the reference checkpoint T1:

- **Model:** hybrid Model A, X-conditioned, with a distinct spectrum evenly spaced in $[0,1]$.
- **Targets and inputs:** C-only conditioning and fixed signed targets.
- **Network:** three hidden layers of width 256 per head, for 356,424 parameters.
- **Training:** 3,000 epochs of AdamW, batch size 128, learning rate $10^{-3}$.
- **Evaluation:** seeds 0–2, 20 exponential flow steps.

Refinement uses 200 steps, step size 1.0 and $\beta=0.1$. Rows labeled C+D also use the state feature $D$.

### 4.1 Data

Isomorphism classes are assigned to exactly one split. The reassigned split uses a different class-to-split assignment and measures sensitivity to how the six-node structures are partitioned.

| Split | Pairs | Original classes | Reassigned classes |
|---|---:|---:|---:|
| Training | 2,048 | 104 | 103 |
| Validation | 256 | 18 | 19 |
| Test | 512 | 27 | 30 |

### 4.2 Q1: generator ablation (C+D conditioning, fixed-sign targets)

| Generator | Spectrum | Valid (%) | FM loss | Blocked error |
|---|---|---:|---:|---:|
| Direct FM | — | 25.07 | 0.2131 | 0.086 |
| Pure bracket | Distinct | 6.51 | 0.4363 | 0.209 |
| Pure bracket | Repeated | 3.65 | 0.4260 | 0.231 |
| **Hybrid Model A** | Distinct | **29.30** | **0.1897** | 0.078 |
| Hybrid Model A | Repeated | 26.11 | 0.1953 | 0.082 |

The blocked error of the repeated-spectrum pure bracket attains the structural lower bound of 0.2312 exactly. Nearest-sign targets shorten the mean six-node path from 4.55 to 3.35, but the standalone valid rate of the C-conditioned hybrid falls from 29.49% to 6.45%.

### 4.3 Q2: refinement and concentration (original test split)

| Start | Update | Valid (%) | Within 0.25 of a valid lift (%) | Graph energy |
|---|---|---:|---:|---:|
| Haar | None | 0.20 | 0.00 | 0.2375 |
| Haar | Descent | 37.50 | 37.30 | 0.0479 |
| Haar | Fixed-temperature noise | 59.11 | 0.00 | 0.0691 |
| Model A | None | 29.49 | 7.23 | 0.1637 |
| Model A | Descent | 84.31 | 84.31 | 0.0125 |
| Model A | Fixed-temperature noise | 85.61 | 0.07 | 0.0155 |

Temperatures were selected on the validation set: 0.01 for Haar starts, and 0.003, 0.001 and 0.003 for the three learned starts.

**Multi-solution benchmark.** This uses 24 held-out structures with 2–24 valid correspondences each, and 1,024 draws per pair and seed.

| Sampler | Valid (%) | Coverage (%) | TV (all) | TV (valid only) |
|---|---:|---:|---:|---:|
| Uniform permutations | 0.94 | 75.69 | 0.991 | 0.315 |
| Uniform within mask | 57.11 | 98.61 | 0.439 | 0.055 |
| Hungarian on features | 50.00 | 10.76 | 0.892 | 0.785 |
| Model A | 31.22 | 99.19 | 0.689 | 0.093 |
| Model A with mask | 57.16 | 99.19 | 0.453 | 0.086 |
| **Model A with Langevin** | **91.16** | **100.00** | **0.121** | 0.057 |
| Exact uniform sampler | 100.00 | 100.00 | 0.026 | 0.026 |

### 4.4 Q3: integration (20 flow steps, no refinement)

| Method | Valid (%) | Endpoint error | Max. orthogonality error | Seconds / 512-pair batch |
|---|---:|---:|---:|---:|
| Euler | 29.69 | 0.333 | 8.60e-1 | 0.151 |
| Exponential | 29.49 | 0.158 | 9.02e-15 | 0.166 |
| Cayley | 29.30 | 0.160 | 6.01e-15 | 0.159 |
| Full Givens | 29.49 | 0.168 | 6.45e-15 | 0.184 |
| Top-5 Givens | 21.35 | 1.137 | 3.81e-15 | 0.170 |

Benchmarked on isolated random generators with $n$ from 8 to 128, a Cayley step is about 3–3.6 times faster than a matrix-exponential step. The sequential Python Givens implementation is slower than the dense exponential at every tested size.

### 4.5 Controlled solver comparison

All refined rows use the same energy, decoder and 200 descent steps. The table shows validity in percent; the last two columns give the median wall time per 512-pair batch on one CPU thread.

| Method | Original (%) | Reassigned (%) | Time, original (s) | Time, reassigned (s) |
|---|---:|---:|---:|---:|
| Model A alone | 29.49 | 29.75 | 0.073 | 0.073 |
| Hungarian on structural cost C | 69.92 | 81.64 | 0.005 | 0.005 |
| Unperturbed Hungarian + descent | 69.92 | 81.64 | — | — |
| Haar + descent | 37.50 | 33.98 | 0.297 | 0.297 |
| Model A + descent | 84.31 | 80.14 | 0.367 | 0.371 |
| Model A + descent, Cayley in both stages | 84.18 | 80.14 | 0.280 | 0.280 |
| SVD feature start + descent | 83.79 | 88.87 | 0.300 | 0.301 |
| **Perturbed Hungarian + descent** | **97.72** | **98.50** | 0.302 | 0.306 |
| Exact search within compatibility mask | 100.00 | 100.00 | 0.008 | 0.007 |

At a signed permutation, the energy gradient vanishes even when the matching is wrong. That is why unperturbed Hungarian starts gain nothing from descent. Perturbing the start lets descent recover 92.42% of the original-split cases that Hungarian misses.

**Matched learned ablation.** Each comparison uses the same features and training budget. Intervals are 95% bootstrap intervals over graph structures.

| Comparison | Model A + descent (%) | Direct FM + descent (%) | Paired advantage (points) |
|---|---:|---:|---:|
| Original split, C+D | 84.57 | 79.82 | 4.75 [2.04, 6.92] |
| Reassigned split, C | 80.14 | 76.50 | 3.65 [0.41, 6.55] |

The Q-conditioned hybrid reaches 86.59% after refinement; its paired advantage over the matched X-conditioned hybrid is 2.02 [−0.07, 3.76]. For the single 6,000-epoch seed, the C model improves from 28.91% to 40.63% on its own and from 83.59% to 89.06% after refinement.

## 5. Reproducing the report

### 5.1 Commands

All commands run from the repository root. They read the saved checkpoints and write new outputs to a fresh time-stamped directory under `results/final_controls/`. Earlier records are never overwritten.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt   # torch 2.15.0, numpy 1.26.4, scipy 1.16.2, pytest 9.2.0
python experiments/final_controls.py                  # Table 6, Figure 6 and the paired comparisons
python experiments/distribution.py --replay-archive   # Table 4 and the archive comparison
python -m pytest -q
```

`final_controls.py` accepts `--split original resplit`, `--seeds 0 1 2` and `--timing-repeats N` to run a subset. A run with one split and one seed takes about 30 seconds on a single CPU core.

In the pinned environment, the replay reproduced all S1–S6 validity rates for the three seeds. The distribution replay matched all 576 arrays of sampled correspondences, and all 63 tests passed.

### 5.2 Expected deviations

- **SVD feature start.** In most test pairs the feature similarity matrix is rank-deficient, because nodes with identical descriptors give identical rows. Its orthogonal projection is therefore not unique and depends on the linear-algebra backend. The validation-selected bandwidth, and with it this row, can change between machines; one re-run gave 88.09% and 87.89%.
- **Timing-calibrated arms.** The matched-latency step counts come from wall-clock measurements, so they depend on the machine.
- **Absolute wall times** depend on the CPU. The timings above are from the original follow-up run.
- **Distribution replay.** A re-run on another machine matched 575 of the 576 arrays. The one differing array changes the overall TV by $2\times10^{-5}$.

### 5.3 Experiment records

| Record | Contents |
|---|---|
| `results/final_research/20261203_223307/` | Model training runs and `checkpoint_best.pt` files, ablations, temperature sweep and integration benchmark. Start with `analysis.md` and `summary.csv`. |
| `results/final_controls/20261204_172924/` | Paired initializer comparisons, validation settings, per-pair results and timings (source of Table 6 and Figure 6). |
| `results/final_controls/20261204_173204/` | Repeated draws, conditional metrics and archive verification (source of Table 4). |
| `results/final_controls/20261205_203449/` | Re-run of the paired initializer comparisons (report §A.2). |
| `results/final_controls/20261205_204001/` | Re-run of the distribution replay and archive comparison (report §A.2). |
| `results/final_controls/20261204_172523/` | An earlier run of `final_controls.py`, superseded by `20261204_172924`; kept for provenance only. |
| `results/learning_diagnostics/` | Earlier diagnostic campaign on weak graph conditioning, which motivated the C and D features. Kept as a historical record. |

In each record, every seed's `config.json` and `metadata.json` identify the source checkpoint (with its SHA-256 hash) and the data fingerprints. `validation.json` records the selected perturbation scale, SVD bandwidth and timing calibration. `archive_replay.json` and `archive_comparison.json` record the checks against the archived results.

**Naming note:** the "SVD feature start" in the report appears as `polar` in the code and in the result CSV files. It is the determinant-corrected polar factor, obtained by SVD, of an entrywise feature-similarity matrix. In the same files, `hybrid_c` is the reference Model A (T1), `equal_steps` means 200 descent steps, and `resplit` is the reassigned split.

## 6. Repository structure

```text
.
├── 6617_Team34_Final_Project.pdf   # final report
├── README.md
├── requirements.txt                # unpinned dependencies for the quick start
├── requirements-reproduce.txt      # pinned versions used for the report
├── main.py                         # four-node smoke test
├── data.py                         # graph generation, isomorphism classes and splits
├── geometry.py                     # SO(n) sampling, signed lifts, skew logarithm, assignment decoding
├── features.py                     # node descriptors, structural cost C, mismatch D, compatibility mask
├── models.py                       # direct, pure double-bracket and hybrid generators (Model A)
├── losses.py                       # flow-matching loss
├── pipeline.py                     # training, sampling and evaluation loops
├── energy.py                       # energy, projected gradient, descent and Langevin refinement
├── integrators.py                  # Euler, exponential, Cayley and Givens steps
├── metrics.py                      # validity, orthogonality and distance metrics
├── experiments/
│   ├── campaign.py, train_research.py      # training campaign
│   ├── stochastic.py, distribution.py      # Q2 experiments
│   ├── integration.py                      # Q3 benchmark
│   ├── bound_check.py, target_study.py     # Q1 diagnostics
│   ├── final_controls.py                   # controlled solver comparison
│   ├── aggregate.py, evaluation.py, plots.py
│   └── diagnostics.py, baselines.py, ...   # earlier learning diagnostics
├── tests/                          # 63 unit and regression tests
└── results/                        # experiment records (Section 5.3)
```

## 7. Limitations

- The test sets contain only 27 and 30 distinct six-node structures, and the reassigned split overlaps structurally with the original split. The results describe generalization within this six-node benchmark. An earlier eight-node unique-solution diagnostic performed poorly, and the refined method has no comparable eight-node evidence.
- Only pairs that are already isomorphic are studied.
- The exact-search baseline relies on a strong feature mask and very small graphs. The solver ranking is specific to this graph size and mask.
- Some nearest-sign ablations and the 6,000-epoch result use a single seed.
- The temperature sweep and mixing check describe particular schedules and a small system. TV and coverage depend on the number of draws, and the timings apply to the tested CPU and batch size.

## 8. Author contributions

| Author | Contributions |
|---|---|
| **Ji Wang** (`jw4809`) | Led the overall research design and development of Model A: the orthogonal flow-matching framework, graph conditioning, training pipeline and learning diagnostics. Primary responsibility for Q1: expressivity theory, spectral and residual ablations, and sign-symmetry analysis. Coordinated the experimental study, integrated the results, and led the drafting and revision of the report. |
| **Lechen Gong** (`lg3438`) | Primary responsibility for Q2: energy formulation, derivation of the orthogonal Langevin dynamics, and analysis of low-temperature concentration and equilibrium uniformity. Developed and evaluated deterministic and stochastic refinement, and analyzed the multi-solution sampling results (validity, coverage and total variation). |
| **Yueqian Guo** (`vg2586`) | Primary responsibility for Q3: implementation and comparison of the Euler, exponential, Cayley and Givens integrators, and evaluation of numerical accuracy, orthogonality and computational efficiency. Conducted the controlled initializer and runtime comparisons, and contributed to the reproducibility checks and the presentation of results. |

All three authors contributed to interpreting the findings and preparing the final report.

## 9. References

1. Machine Learning & High-Dimensional Data Mining. *Projects List*, Problem 1: Isospectral Gradient Flows, Sections 1.1–1.3. Course handout, September 30, 2026.
2. R. W. Brockett. Dynamical systems that sort lists, diagonalize matrices and solve linear programming problems. *Proceedings of the 27th IEEE Conference on Decision and Control*, 1988.
3. R. T. Q. Chen and Y. Lipman. Flow matching on general geometries. *ICLR*, 2024. arXiv:2302.03660.
4. H. W. Kuhn. The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1–2):83–97, 1955.
5. SciPy documentation. `scipy.optimize.linear_sum_assignment`, SciPy 1.16.2.
6. A. Iserles, H. Z. Munthe-Kaas, S. P. Nørsett and A. Zanna. Lie-group methods. *Acta Numerica*, 9:215–365, 2000.
