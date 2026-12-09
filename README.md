# Isospectral Gradient Flows for Graph Isomorphism

**Machine Learning and High-Dimensional Data Mining — Project 1 (Model A)**  
December 2026

**Authors:** Ji Wang (`jw4809`), Lechen Gong (`lg3438`), Yueqian Guo (`vg2586`)

## Overview

This project investigates conditional generative modeling for combinatorial optimization on the special orthogonal group. Using synthetic graph isomorphism as a controlled benchmark, we train a double-bracket flow-matching model, recover discrete graph correspondences by linear assignment, and study energy-based refinement and structure-preserving numerical integration.

The project addresses all three questions in the course handout:

1. **Expressivity:** When can a prescribed conditional probability path on an isospectral manifold be represented by a learned double-bracket vector field?
2. **Stochastic concentration:** Can stochastic orthogonal dynamics concentrate near valid permutation matrices?
3. **Efficient integration:** How can these dynamics be integrated efficiently while preserving their geometric structure?

All three questions are addressed through mathematical analysis and numerical experiments. The main empirical finding is that the learned flow provides a useful initialization for manifold optimization and stochastic generation, even though it is not a competitive standalone solver on these small graphs. Strong classical initializations remain more effective for single-solution recovery. The accompanying report contains the full proofs, experimental analysis, figures and reproducibility appendix.

## Author Contributions

| Author | Contributions |
|---|---|
| **Ji Wang (`jw4809`)** | Led the research design, Model A development, graph conditioning, training pipeline and learning diagnostics. Led Q1, including expressivity theory, spectral/residual ablations and sign-symmetry analysis. Coordinated experiments and led report integration and revision. |
| **Lechen Gong (`lg3438`)** | Led Q2, including the energy formulation, orthogonal Langevin dynamics, equilibrium concentration and uniformity analysis. Developed and evaluated deterministic/stochastic refinement and multi-solution sampling. |
| **Yueqian Guo (`vg2586`)** | Led Q3, including numerical integrators, convergence and orthogonality analysis, controlled initializer comparisons, runtime benchmarks and reproducibility checks. |

All authors contributed to interpreting the results and preparing the final report.

## Quick Start

Run the following commands from the repository root. Python 3.12 and a CPU are sufficient for the basic example; no external dataset is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m pytest -q
```

The four-node example is a smoke test of the training and sampling pipeline, not a reproduction of the final six-node results. For the reported experiments, use the pinned dependencies and saved checkpoints described in [Reproducibility](#reproducibility).

## Method

### Model A: Double-bracket flow matching

For adjacency matrices $A$ and $B$, a permutation matrix $P$ is valid if $B=PAP^\top$. We lift the discrete target into $SO(n)$ to ensure that the initial and final states belong to the same connected component:

$$
Q_0\sim\mathrm{Haar}(SO(n)),\qquad
\widetilde P=P\,\mathrm{diag}(\det P,1,\ldots,1).
$$

The training trajectory and its target skew-symmetric generator are

$$
\Omega^\star=\log(Q_0^\top\widetilde P),\qquad Q_t=Q_0\exp(t\Omega^\star).
$$

With a fixed diagonal spectrum $\Lambda$ and $X_t=Q_t\Lambda Q_t^\top$, Model A predicts

$$
\Omega_\theta(Q_t,c,t)=[Q_t^\top N_\theta(X_t,c,t)Q_t,\Lambda]+R_\theta(Q_t,c,t),
\qquad c=(A,B).
$$

The two MLP heads produce a symmetric matrix $N_\theta$ and a skew-symmetric residual $R_\theta$. Training minimizes the mean squared generator error per matrix entry. At inference, the model integrates $\dot Q=Q\Omega_\theta$ without access to the target permutation and decodes the endpoint by maximizing the assignment score on $|Q|$.

Graph conditioning includes the adjacency matrices and a structural matching cost $C$: for $d=A\mathbf 1$, the node descriptors are $F(A)=[d,Ad,A^2d]$. The entries of $C$ compare the descriptors of nodes in $B$ and $A$; the implementation standardizes features using training-set statistics. An optional mismatch feature $D=B-MAM^\top$, where $M=Q\odot Q$, is also studied.

### Deterministic and stochastic refinement

Let $M(Q)=Q\odot Q$. We use the normalized energy

$$
E_c(Q)=\frac{\|B-M(Q)AM(Q)^\top\|_F^2}{n^2}
+\beta\left(1-\frac{1}{n}\sum_{i,j}Q_{ij}^4\right),\qquad \beta>0.
$$

The finite-step refinement is

$$
G_c(Q)=\mathrm{skew}(Q^\top\nabla_Q E_c(Q)),\qquad
Q_{k+1}=Q_k\exp\left(-hG_c(Q_k)+\sqrt{2T_kh}\,Z_k\right),
$$

where $Z_k$ is standard Gaussian in an orthonormal skew-symmetric basis. Setting $T_k=0$ gives deterministic energy descent. Both stages admit structure-preserving updates; refinement requires no additional neural network training.

```text
Graph pair (A, B) + Haar SO(n) start
    -> conditional Model A flow (20 steps)
    -> optional energy descent / Langevin refinement
    -> Hungarian recovery on absolute matrix entries
    -> verify B = P A P^T
```

## Experimental Setup

Graphs are sampled from the Erdos–Renyi model with edge probability 0.5 and relabeled by uniformly sampled permutations. Fresh random vertex labels are generated within graph structures during training. Isomorphism classes are disjoint between training, validation and test within each split. The reassigned split changes the class allocation and is a sensitivity check, not a wholly independent graph collection across campaigns.

| Dataset | Graph pairs | Original classes | Reassigned classes |
|---|---:|---:|---:|
| Training | 2,048 | 104 | 103 |
| Validation | 256 | 18 | 19 |
| Test | 512 | 27 | 30 |

The reference model (`T1_C_fixed`) uses six nodes, the original X-conditioned hybrid generator, structural cost C, fixed signed targets and distinct eigenvalues evenly spaced in [0, 1]. Each head has three hidden layers of width 256 (356,424 total parameters). Training uses AdamW, batch size 128, learning rate 0.001, 3,000 epochs and seeds 0, 1 and 2. Checkpoints are selected by held-out flow-matching loss. The geometry uses float64 and the network float32; the integration-accuracy benchmark uses float64 throughout.

The primary metric is **valid solution rate**, the fraction of decoded permutations satisfying the graph identity. Exact label accuracy is secondary because a graph pair can admit multiple valid answers. Distributional evaluation includes coverage and total variation (TV), counting invalid output mass. Paired uncertainty intervals resample whole isomorphism classes rather than treating relabeled pairs as independent graph structures.

## Results

### Learning diagnostics

The original four-node model showed little sensitivity to graph conditioning: its validity was 17.4% with correct graphs and 16.0% with shuffled graphs, versus a 16.9% random baseline. The oracle generator recovered the correct permutation every time, and a fixed-pair model achieved 92–94% validity from new initial states. These diagnostics motivated structural matching features and fresh training labels rather than changes to the underlying geometry.

### Q1. Expressivity of double-bracket flows

For $S=Q^\top NQ$, the bracket satisfies $[S,\Lambda]_{ij}=(\lambda_j-\lambda_i)S_{ij}$. It spans all skew-symmetric generators at a fixed $Q$ if the spectrum is distinct. Repeated eigenvalues block rotations within equal-eigenvalue eigenspaces; an unrestricted skew residual can recover these directions. The blocked directions leave $X$ unchanged, so the double bracket still spans the tangent space of the isospectral orbit for repeated spectra.

For a smooth, strictly positive normalized density path on a compact connected orbit, the weighted Poisson equation produces a tangent field satisfying the continuity equation. The orbit tangent-space result then provides a double-bracket representation. This is a sufficient condition for regular density paths, not a guarantee of learnability by a finite network or of exact atomic transport by a regular finite-time ODE.

Fixed-sign ablation on the original split (C+D conditioning, three seeds, comparable parameter counts and training budgets):

| Generator | Spectrum | Valid (%) | FM loss |
|---|---|---:|---:|
| Direct FM | — | 25.07 | 0.2131 |
| Pure double bracket | Distinct | 6.51 | 0.4363 |
| Pure double bracket | Repeated | 3.65 | 0.4260 |
| Hybrid Model A | Distinct | **29.30** | **0.1897** |
| Hybrid Model A | Repeated | 26.11 | 0.1953 |

The repeated-spectrum pure model attains the structural blocked-entry error bound of 0.2312; adding the residual reduces the blocked error to 0.082. An X-conditioned pure bracket also obeys sign equivariance across lifts of the same isospectral matrix. Nearest-sign targets respect this symmetry away from ties and branch ambiguities, but shorten the average path from 4.55 to 3.35 while reducing C-only hybrid validity from 29.49% to 6.45%. Shorter transport paths do not necessarily produce an easier learning problem.

### Q2. Stochastic concentration and conditional generation

For isomorphic input graphs, the global minimizers of $E_c$ are exactly the valid signed permutations in $SO(n)$. Orthogonal Langevin dynamics at fixed temperature $T>0$ have Gibbs invariant density proportional to $\exp(-E_c/T)$ with respect to Haar measure. Compactness gives concentration near the minima as $T\to0$. In this particular energy, signed automorphism symmetries act transitively on the valid signed minima and preserve the energy and volume. Together with the equal number of signed lifts per permutation, this implies a uniform decoded low-temperature equilibrium limit over valid permutations.

This equilibrium statement is distinct from finite-time sampling: low temperatures can mix slowly, and a finite-step scheme or annealing schedule need not reach equilibrium.

Original six-node test split (512 pairs; 200 refinement steps where applicable, $h=1$, $\beta=0.1$):

| Initialization | Refinement | Valid (%) | Within 0.25 of a valid signed lift (%) |
|---|---|---:|---:|
| Haar | None | 0.20 | 0.00 |
| Haar | Descent | 37.50 | 37.30 |
| Haar | Fixed noise | 59.11 | 0.00 |
| Model A | None | 29.49 | 7.23 |
| Model A | Descent | 84.31 | **84.31** |
| Model A | Fixed noise | **85.61** | 0.07 |

Noise improves exploration, particularly from Haar starts, but fixed-temperature endpoints remain dispersed. The gain of fixed noise over learned-start descent is 1.30 percentage points (paired 95% interval [-0.69, 3.12]). Cooling helps finite-time concentration.

A separate multi-solution benchmark uses 24 held-out conditions, 2–24 valid correspondences per condition, and 1,024 draws per condition and seed:

| Sampler | Valid (%) | Coverage (%) | TV (all) | TV (valid only) |
|---|---:|---:|---:|---:|
| Uniform permutations | 0.94 | 75.69 | 0.991 | 0.315 |
| Uniform within mask | 57.11 | 98.61 | 0.439 | 0.055 |
| Hungarian on features | 50.00 | 10.76 | 0.892 | 0.785 |
| Model A | 31.22 | 99.19 | 0.689 | 0.093 |
| Model A + mask | 57.16 | 99.19 | 0.453 | 0.086 |
| Model A + Langevin | **91.16** | **100.00** | **0.121** | 0.057 |
| Exact uniform sampler | 100.00 | 100.00 | 0.026 | 0.026 |

The reduction in overall TV comes mainly from reducing invalid output mass. The exact uniform sampler's empirical TV is nonzero because of finite-sample fluctuations. These results belong to the multi-solution subset, not the full 512-pair test split.

### Q3. Structure-preserving integration

Exponential Euler and Cayley updates preserve orthogonality by construction. Cayley uses a linear solve to apply $(I-h\Omega/2)^{-1}(I+h\Omega/2)$, approximating the frozen-generator exponential through order $h^2$. Both are generally first-order schemes for the state-dependent ODE. Full Givens splitting also preserves orthogonality and exhibits first-order convergence; fixed top-k truncation adds an error that decreasing the step size does not generally remove.

Learned flow only, 20 steps, original split, seconds per 512-pair batch:

| Integrator | Valid (%) | Endpoint error | Max. orthogonality error | Time (s) |
|---|---:|---:|---:|---:|
| Euler | 29.69 | 0.333 | 8.60e-1 | 0.151 |
| Exponential | 29.49 | 0.158 | 9.02e-15 | 0.166 |
| Cayley | 29.30 | 0.160 | 6.01e-15 | 0.159 |
| Full Givens | 29.49 | 0.168 | 6.45e-15 | 0.184 |
| Top-5 Givens | 21.35 | 1.137 | 3.81e-15 | 0.170 |

The endpoint reference uses 1,600 exponential steps. In isolated step benchmarks, Cayley is about 3–3.6 times faster than the matrix exponential for dimensions 8–128, although both have typical cubic dense complexity. The end-to-end improvement for the learned flow alone is much smaller. Using Cayley in both the learned and refinement stages reduces full batch time by approximately 24–25% with nearly unchanged validity. The sequential Python Givens implementation is not faster than dense exponential updates on the tested sizes.

### Controlled solver comparison

The final follow-up evaluates learned and non-learned initialization under the same energy, decoder and 200-step descent budget. The original and reassigned test splits each contain 512 pairs. Classical perturbation and SVD bandwidth are selected on validation data.

| Method | Original (%) | Reassigned (%) |
|---|---:|---:|
| Hungarian on structural cost | 69.92 | 81.64 |
| Unperturbed Hungarian + descent | 69.92 | 81.64 |
| Haar + descent | 37.50 | 33.98 |
| Model A + descent | 84.31 | 80.14 |
| Model A + descent (Cayley in both stages) | 84.18 | 80.14 |
| SVD feature start + descent (archived run) | 83.79 | 88.87 |
| Perturbed Hungarian + descent | **97.72** | **98.50** |
| Exact search within compatibility mask | **100.00** | **100.00** |

An incorrect signed permutation can have zero tangent energy gradient, so unperturbed Hungarian initialization may not move. Perturbing the signed Hungarian solution provides a stronger baseline. On the original split, perturbed Hungarian with descent takes 0.302 s per batch, compared with 0.367 s for refined Model A and 0.280 s for the Cayley variant. Matched-latency controls retain the advantage of perturbed Hungarian over the exponential learned pipeline.

With matched inputs and training budgets, the hybrid generator improves over Direct FM after refinement: 84.57% vs. 79.82% on the original split (C+D), and 80.14% vs. 76.50% on the reassigned split (C). The paired 95% intervals for the improvements are [2.04, 6.92] and [0.41, 6.55] percentage points, respectively. This supports a benefit of the learned bracket relative to the matched learned baseline, not superiority over classical solvers.

## Repository Guide

The principal modules and experiment entry points are listed below; the campaign-specific analysis files and report appendix document the full experiment configurations.

| Path | Purpose |
|---|---|
| `main.py` | Minimal end-to-end example |
| `data.py` | Synthetic graph generation and isomorphism-class splits |
| `geometry.py` | Orthogonal sampling, signed lifts, matrix logarithms and recovery |
| `models.py` | Direct, pure double-bracket and hybrid generators |
| `features.py`, `losses.py` | Graph conditioning and training objectives |
| `pipeline.py`, `metrics.py` | Training, sampling and evaluation |
| `energy.py`, `integrators.py` | Energy-based refinement and numerical integration |
| `experiments/` | Diagnostic, research, solver comparison and distribution experiments |
| `tests/` | Mathematical and implementation checks |
| `results/` | Archived configurations, checkpoints, logs and results |
| `requirements-reproduce.txt` | Pinned environment for report reproduction |

## Reproducibility

The report documents the reference implementation at commit `11684c3` and subsequent experimental records. For the archived follow-up, the recorded environment is Python 3.12.8, PyTorch 2.15.0, NumPy 1.26.4 and SciPy 1.16.2. The following commands use saved checkpoints and write new follow-up outputs rather than overwriting historical results:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python experiments/final_controls.py
python experiments/distribution.py --replay-archive
python -m pytest -q
```

Matplotlib is optional for plotting. The full model-training and ablation reproduction commands are documented in the original campaign analysis; the commands above reproduce the follow-up controls and archived distribution evaluations, not a full retraining of every model.

### Experiment records

| Archived directory | Contents |
|---|---|
| [`results/learning_diagnostics/`](results/learning_diagnostics/) | Initial diagnostics and learning ablations |
| [`results/final_research/20261203_223307/`](results/final_research/20261203_223307/) | Main research campaign; see [`analysis.md`](results/final_research/20261203_223307/analysis.md) and [`summary.csv`](results/final_research/20261203_223307/summary.csv) |
| [`results/final_controls/20261204_172924/`](results/final_controls/20261204_172924/) | Controlled initializer comparisons and timings |
| [`results/final_controls/20261204_173204/`](results/final_controls/20261204_173204/) | Multi-solution distribution evaluation and replay |
| [`results/final_controls/20261205_203449/`](results/final_controls/20261205_203449/) | Re-run of initializer comparisons |
| [`results/final_controls/20261205_204001/`](results/final_controls/20261205_204001/) | Re-run of distribution replay |

The report's separate Linux re-run passed all 63 tests and the four-node smoke test. All 18 archived S1–S6 validity rates were reproduced exactly; 575 of 576 sampled-correspondence arrays matched the archive, with a change of only $2\times10^{-5}$ in overall TV. The SVD initializer and timing-calibrated arms are exceptions to exact numerical reproduction: rank-deficient feature similarity matrices can lead to non-unique orthogonal projections and different selected bandwidths. Absolute wall times also depend on the machine.

**Result preservation:** all 918 pre-existing result files retained their SHA-256 fingerprints during the report re-run. Keep archived results read-only. New experiments must use a new campaign/run ID and preserve configuration, seeds, checkpoint/data fingerprints, metrics, per-sample outputs, logs and checkpoints where applicable. Do not delete historical runs to force a fresh reproduction.

## Limitations and Future Work

The required course study is complete. The conclusions are limited to small, already-isomorphic graphs: the two test splits cover only 27 and 30 structures, and there is no comparable final refined benchmark at eight nodes. The low-temperature equilibrium result does not certify finite-time mixing, and runtime depends on the device and implementation. Some longer-training and nearest-sign ablations use a single seed. The SVD initialization baseline is sensitive to the numerical backend.

Natural extensions beyond the submitted study are:

- Evaluate the refined models on larger graphs with strong classical and exact-search baselines.
- Repeat the 6,000-epoch and exploratory sign-symmetry experiments across additional seeds.
- Investigate scalable sparse integration with vectorized or compiled rotation kernels and controlled truncation error.
- Study finite-time mixing and temperature schedules on larger multi-solution problems.

## References

- Course handout, *Machine Learning & High-Dimensional Data Mining: Projects List*, September 30, 2026, Problem 1.
- R. W. Brockett, “Dynamical systems that sort lists, diagonalize matrices and solve linear programming problems,” IEEE CDC, 1988.
- R. T. Q. Chen and Y. Lipman, “Flow Matching on General Geometries,” ICLR, 2024.
- H. W. Kuhn, “The Hungarian method for the assignment problem,” *Naval Research Logistics Quarterly*, 1955.
- A. Iserles, H. Z. Munthe-Kaas, S. P. Nørsett and A. Zanna, “Lie-group methods,” *Acta Numerica*, 2000.
