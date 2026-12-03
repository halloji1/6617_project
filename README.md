# Double-Bracket Flow Matching for Combinatorial Optimization

Course project: **Machine Learning & High-Dimensional Data Mining — Problem 1, Model A**.

This project studies conditional generative models for combinatorial optimization on the orthogonal group. We use graph isomorphism as a controlled test problem, learn a double-bracket velocity field through flow matching, and recover discrete permutation matrices from continuous trajectories.

The project addresses three questions from the course handout:

1. Under which circumstances can a prescribed conditional probability path on an isospectral manifold be represented by a learned double-bracket vector field?
2. Can we design stochastic orthogonal dynamics whose terminal distribution concentrates near permutation matrices?
3. How can we efficiently integrate these dynamics while preserving their geometric structure?

We first implement the original Model A and study its expressivity through ablation. We then add two lightweight extensions: stochastic energy-guided refinement and structure-preserving numerical integration. Both extensions reuse the trained model and require no additional neural network training.

## 1. Mathematical Background

### 1.1 Graph isomorphism and continuous relaxation

Let $A,B\in\{0,1\}^{n\times n}$ be adjacency matrices of two undirected graphs. A permutation matrix $P\in\mathcal P_n$ represents a vertex correspondence. The graph isomorphism problem is to find $P$ such that

$$
B=PAP^\top.
$$

Equivalently, we seek to minimize $\|B-PAP^\top\|_F^2$ over permutation matrices. Here $\|M\|_F^2=\sum_{ij}M_{ij}^2$.

Every permutation matrix satisfies $P^\top P=I$. Therefore, the discrete space $\mathcal P_n$ is a subset of the orthogonal group

$$
O(n)=\{Q\in\mathbb R^{n\times n}:Q^\top Q=I\}.
$$

Instead of searching directly over the $n!$ possible permutations, we learn a continuous dynamical system on an orthogonal matrix space and subsequently recover discrete solutions. The objective is to learn a conditional distribution $p_\theta(P\mid c)$, where $c=(A,B)$, rather than only a single solution. A graph pair may admit multiple valid vertex correspondences.

### 1.2 Orthogonal dynamics and Lie algebra

Differentiating the orthogonality constraint gives

$$
\dot Q^\top Q+Q^\top\dot Q=0.
$$

Let $\Omega=Q^\top\dot Q$. Then $\Omega^\top=-\Omega$, and consequently

$$
\dot Q=Q\Omega,\qquad \Omega\in\mathfrak{so}(n),
$$

where $\mathfrak{so}(n)$ is the space of skew-symmetric matrices, with dimension $n(n-1)/2$. The tangent space at $Q$ is $T_QO(n)=Q\mathfrak{so}(n)$.

For a constant generator $\Omega$, the exact solution is

$$
Q_t=Q_0\exp(t\Omega).
$$

The matrix exponential is defined by $\exp(M)=\sum_{k=0}^\infty M^k/k!$. Since $\exp(t\Omega)^\top=\exp(-t\Omega)$, this evolution preserves orthogonality. A state-dependent skew-symmetric generator likewise defines a tangent vector field on the group.

### 1.3 Isospectral manifolds

Let $\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_n)$ be fixed and define

$$
X=Q\Lambda Q^\top,\qquad
\mathcal M_\Lambda=\{Q\Lambda Q^\top:Q\in O(n)\}.
$$

Every $X\in\mathcal M_\Lambda$ is symmetric and has the same eigenvalues as $\Lambda$. Changing $Q$ rotates the eigenvectors without changing the spectrum.

With the commutator $[U,V]=UV-VU$, differentiating $X$ yields

$$
\dot X=Q[\Omega,\Lambda]Q^\top=[K,X],
\qquad K=Q\Omega Q^\top.
$$

The mapping $Q\mapsto X$ is not injective. Any orthogonal matrix $D$ commuting with $\Lambda$ satisfies $(QD)\Lambda(QD)^\top=X$. This distinction matters when studying expressivity on $O(n)$ versus on $\mathcal M_\Lambda$.

### 1.4 Double-bracket flow

For a symmetric matrix $N$, the classical double-bracket dynamics are

$$
\dot X=[X,[X,N]].
$$

A corresponding evolution on the orthogonal group is

$$
\dot Q=Q[Q^\top NQ,\Lambda].
$$

Indeed, $S=Q^\top NQ$ is symmetric, so $[S,\Lambda]$ is skew-symmetric, and

$$
Q^\top\dot XQ=[[S,\Lambda],\Lambda]
=[\Lambda,[\Lambda,S]].
$$

For a fixed $N$, this is a gradient-like ascent flow for $F(X)=\mathrm{Tr}(NX)$ on the isospectral manifold:

$$
\frac{dF}{dt}=\|[X,N]\|_F^2\geq 0.
$$

Classical double-bracket flows can encode sorting and related optimization problems. In Model A, $N$ is replaced by a learned symmetric matrix function $N_\theta(X,c,t)$. The resulting dynamics preserve the algebraic structure, but state- and time-dependent $N_\theta$ does not automatically guarantee ascent of a fixed objective.

### 1.5 Flow matching

Flow matching learns a time-dependent vector field that transports a source distribution to a target distribution. In Euclidean space, a simple conditional path is

$$
x_t=(1-t)x_0+tx_1,\qquad \dot x_t=x_1-x_0.
$$

A neural network is trained to predict the conditional velocity using a squared-error loss. At the population optimum, the predicted velocity is the conditional expectation of the pathwise velocity. This marginal vector field transports the intermediate distributions under the continuity equation, subject to suitable regularity assumptions.

Linear interpolation generally leaves the orthogonal group, so Model A instead uses a matrix exponential path:

$$
Q_t=Q_0\exp(t\Omega),\qquad
\Omega=\log(Q_0^\top P).
$$

When a real skew-symmetric logarithm exists, $Q_t$ remains orthogonal, $Q_1=P$, and $\dot Q_t=Q_t\Omega$. Thus the constant pathwise generator $\Omega$ provides a supervised training target without solving an ODE during training.

## 2. Original Model A

### 2.1 Topological compatibility

The group $O(n)$ has two connected components, characterized by $\det Q=+1$ or $-1$. Continuous orthogonal dynamics cannot change this sign because $\det\exp(\Omega)=1$ for skew-symmetric $\Omega$.

The original interpolation is therefore not valid for arbitrary independent pairs $(Q_0,P)$ with opposite determinants. We use the following implementation convention:

$$
Q_0\sim\mathrm{Haar}(SO(n)),\qquad
\widetilde P=P\,\mathrm{diag}(\det P,1,\ldots,1).
$$

Both endpoints now belong to $SO(n)$, and $|\widetilde P|=P$ (entrywise absolute value). A real skew-symmetric logarithm exists for $Q_0^\top\widetilde P\in SO(n)$, although it is not unique in general and requires numerical care near eigenvalue $-1$.

### 2.2 Model parameterization

Following the handout, predict a skew-symmetric generator of the form

$$
\Omega_\theta(Q_t,c,t)
=[Q_t^\top N_\theta(X_t,c,t)Q_t,\Lambda]
+R_\theta(Q_t,c,t),
\qquad X_t=Q_t\Lambda Q_t^\top.
$$

The two components are obtained by symmetrizing network outputs:

$$
N_\theta=\tfrac12(H_\theta+H_\theta^\top),\qquad
R_\theta=\tfrac12(K_\theta-K_\theta^\top).
$$

For fixed-size graphs, small MLPs are sufficient as a starting architecture. The symmetric head receives flattened $(X_t,A,B,t)$, while the residual head receives $(Q_t,A,B,t)$. A separate optional Q-conditioned symmetric head can be used to isolate the effect of the input representation in the expressivity study.

### 2.3 Training

For each training iteration:

1. Sample a graph pair and its correspondence $(A,B,P)$.
2. Sample $Q_0$ from $SO(n)$ and convert $P$ to $\widetilde P$.
3. Compute $\Omega=\log(Q_0^\top\widetilde P)$ and sample $t\sim U(0,1)$.
4. Construct $Q_t=Q_0\exp(t\Omega)$ and evaluate $\Omega_\theta(Q_t,c,t)$.
5. Minimize the flow matching loss

$$
\mathcal L(\theta)=\mathbb E_{c,P,Q_0,t}\left[\|\Omega_\theta(Q_t,c,t)-\Omega\|_F^2\right].
$$

Since $Q_t$ is orthogonal, matching generators in Frobenius norm is equivalent to matching tangent velocities in the ambient Frobenius metric.

### 2.4 Inference and discrete recovery

Given only $(A,B)$, sample $Q_0$ from the same source distribution and integrate

$$
\dot Q_t=Q_t\Omega_\theta(Q_t,c,t),\quad t\in[0,1].
$$

The default integrator is exponential Euler:

$$
Q_{k+1}=Q_k\exp(h\Omega_\theta(Q_k,c,t_k)),\qquad h=1/K.
$$

Recover a discrete permutation using the Hungarian algorithm with entrywise absolute values:

$$
\widehat P=\underset{P\in\mathcal P_n}{\arg\max}\;\sum_{ij}P_{ij}|(Q_1)_{ij}|.
$$

The absolute value is necessary because the training targets are signed permutations. Repeating the sampling procedure for the same condition produces an empirical conditional distribution of discrete solutions.

A regular finite-time ODE flow cannot exactly collapse a continuous source distribution to finitely many atoms while remaining invertible. We therefore interpret the continuous endpoint as a near-permutation state and use explicit discrete recovery; exact atomic limits may require a singular endpoint vector field.

## 3. Question 1: Expressivity of Double-Bracket Flows

### 3.1 Pointwise expressivity on the orthogonal group

Let $S=Q^\top NQ$. Since $\Lambda$ is diagonal,

$$
[S,\Lambda]_{ij}=(\lambda_j-\lambda_i)S_{ij}.
$$

If the eigenvalues are distinct, every skew-symmetric generator $\Omega$ can be represented at a given $Q$ by choosing

$$
S_{ij}=\frac{\Omega_{ij}}{\lambda_j-\lambda_i}\quad(i\ne j),
\qquad S_{ii}=0,\qquad N=QSQ^\top.
$$

The constructed $S$ is symmetric. Hence the unrestricted double-bracket parameterization is pointwise surjective onto $\mathfrak{so}(n)$ for a simple spectrum.

With repeated eigenvalues, entries connecting equal-eigenvalue directions must vanish. If the distinct eigenvalues have multiplicities $m_1,\ldots,m_s$, the dimension of the image becomes

$$
\frac{n(n-1)}2-\sum_{a=1}^{s}\frac{m_a(m_a-1)}2.
$$

An unrestricted residual can restore those missing directions. However, pointwise surjectivity does not imply that an $X$-conditioned head can represent every $Q$-dependent velocity field: states $Q$ and $QD$ with $D\Lambda=\Lambda D$ share the same $X$, and their pure double-bracket generators must obey the corresponding equivariance relation $\Omega(QD)=D^\top\Omega(Q)D$.

### 3.2 Expressivity on the isospectral manifold

For a tangent vector $V\in T_X\mathcal M_\Lambda$, write $V'=Q^\top VQ$. Then $V'_{ij}=0$ whenever $\lambda_i=\lambda_j$. The double-bracket operator satisfies

$$
\bigl(Q^\top[X,[X,N]]Q\bigr)_{ij}
=(\lambda_i-\lambda_j)^2 S_{ij}.
$$

Choosing $S_{ij}=V'_{ij}/(\lambda_i-\lambda_j)^2$ for unequal eigenvalues and zero otherwise gives $[X,[X,N]]=V$.

Thus an unrestricted symmetric matrix field spans the entire tangent space of the isospectral manifold even with repeated eigenvalues. The missing directions on the orthogonal group correspond to rotations within equal-eigenvalue eigenspaces, which leave $X$ unchanged. A smooth, basis-independent representative is obtained by applying the inverse double-bracket operator on the tangent space (its nonzero spectral gaps are fixed on the orbit).

### 3.3 From vector fields to conditional probability paths

A prescribed probability density path $\rho_t(X\mid c)$ satisfies the continuity equation if there exists a tangent vector field $v_t$ such that

$$
\partial_t\rho_t+\mathrm{div}_{\mathcal M}(\rho_t v_t)=0.
$$

For a sufficiently smooth, strictly positive, normalized density path on a compact connected isospectral manifold, one can construct such a field by solving the weighted Poisson equation

$$
-\mathrm{div}_{\mathcal M}(\rho_t\nabla_{\mathcal M}\phi_t)
=\partial_t\rho_t,
\qquad v_t=\nabla_{\mathcal M}\phi_t.
$$

The right-hand side has integral zero by conservation of total probability. By the tangent-space result above, this field admits a double-bracket representation. With sufficient regularity and neural-network capacity, it can be approximated by a learned symmetric matrix function.

This gives a sufficient condition, not a guarantee for arbitrary singular probability paths or finite neural networks. An additional numerical issue is that small nonzero spectral gaps amplify the inverse operator, potentially making learning poorly conditioned.

### 3.4 Experiment 0: Model A and expressivity ablation

Train the original Model A and compare its generator parameterization against simpler alternatives using identical graph data, loss, optimizer, training budget, and inference procedure.

| ID | Generator | Spectrum |
|---|---|---|
| M1 | Direct skew-symmetric $R_\theta$ | N/A |
| M2 | Pure double-bracket | Distinct |
| M3 | Double-bracket + residual (original Model A) | Distinct |
| M4 | Pure double-bracket | Repeated |
| M5 | Double-bracket + residual | Repeated |

Use spectra with a common range, e.g. evenly spaced values in $[0,1]$ versus two repeated groups at $0$ and $1$. Keep the backbone widths comparable and report parameter counts. If M1–M5 differ substantially in performance, optionally compare Q-conditioned and X-conditioned symmetric heads with the same spectrum to separate pointwise expressivity from information loss.

For the repeated-spectrum pure model, an immediate lower bound on the pathwise loss is

$$
\|\Omega_\theta-\Omega\|_F^2\geq
\sum_{i,j:\lambda_i=\lambda_j}\Omega_{ij}^2.
$$

Compute its empirical average on the validation set and compare it with the observed flow matching loss using the same normalization.

**Metrics:** flow matching loss, valid solution rate, node matching accuracy, conditional distribution coverage and total variation distance. Optionally measure the contribution of forbidden directions to the prediction error separately.

**Research hypothesis:** residuals remove structural restrictions on the generator when eigenvalues repeat, while their benefit for distinct eigenvalues depends on the input representation, network capacity and optimization. The experiment measures actual learning performance; the probability-path representability result is established by the theory in Section 3.3.

## 4. Question 2: Stochastic Orthogonal Dynamics

### 4.1 Energy function

The original Model A uses a random initial state but evolves deterministically conditional on that state. To answer the stochastic-dynamics question explicitly, we add a short Langevin refinement after the learned flow.

For $Q\in SO(n)$, define the permutation energy

$$
E_{\mathrm{perm}}(Q)=n-\sum_{i,j}Q_{ij}^4.
$$

Since $\sum_{ij}Q_{ij}^2=n$ and $|Q_{ij}|\leq1$, this is nonnegative and vanishes exactly at signed permutation matrices. To distinguish valid graph correspondences from arbitrary permutations, define

$$
M(Q)=Q\odot Q,\qquad
E_{\mathrm{graph}}(Q,c)=\|B-M(Q)AM(Q)^\top\|_F^2.
$$

Here $\odot$ is entrywise multiplication. $M(Q)$ is doubly stochastic for orthogonal $Q$ and equals $P$ at any signed representation of $P$.

The combined energy is

$$
E_c(Q)=E_{\mathrm{graph}}(Q,c)+\beta E_{\mathrm{perm}}(Q),\qquad \beta>0.
$$

For isomorphic input graphs, the global minimum is zero and the minimizers are precisely the signed valid graph correspondences in $SO(n)$.

### 4.2 Langevin dynamics and concentration

Let $E_1,\ldots,E_m$ be an orthonormal basis of $\mathfrak{so}(n)$ under the Frobenius metric, with $m=n(n-1)/2$. Under the corresponding bi-invariant Riemannian metric, consider the Stratonovich SDE

$$
dQ_t=-\mathrm{grad} E_c(Q_t)\,dt
+\sqrt{2T}\sum_{j=1}^{m}Q_tE_j\circ dW_t^j.
$$

Both the drift and the diffusion directions are tangent to $SO(n)$. At a fixed temperature $T>0$, the continuous-time diffusion admits the Gibbs invariant distribution with density relative to Haar volume

$$
\pi_T(Q\mid c)=Z_T^{-1}\exp(-E_c(Q)/T).
$$

Let $\mathcal S_c$ denote the zero-energy set and $U$ any open neighborhood of it. Compactness and continuity imply $E_c\geq\delta>0$ outside $U$ if its complement is nonempty. A positive-volume neighborhood of a minimizer has energy below $\delta/2$. Comparing the Gibbs integrals over these regions proves $\pi_T(U^c\mid c)\to0$ as $T\to0$.

For each positive temperature the elliptic diffusion on the connected compact group approaches equilibrium under standard conditions. Consequently, for any fixed neighborhood and desired concentration level, one can first select a sufficiently low temperature and then run the dynamics sufficiently long. This is an existence argument; it does not guarantee rapid mixing, a particular finite-time annealing schedule, or uniform probability over all valid solutions.

### 4.3 Practical stochastic refinement

Use the Frobenius-metric projection of the ambient gradient $G=\nabla_Q E_c(Q)$:

$$
\Omega_E=\mathrm{skew}(Q^\top G),\qquad
\mathrm{grad} E_c(Q)=Q\Omega_E,
$$

where $\mathrm{skew}(H)=(H-H^\top)/2$. Automatic differentiation can compute $G$; no learned score is required.

Starting from the output of Model A, use the exponential update

$$
Q_{k+1}=Q_k\exp\left(-h\Omega_{E,k}+\sqrt{2T_kh}\,Z_k\right),
$$

where $Z_k$ is a standard Gaussian in the skew-symmetric Lie algebra, e.g. $Z_k=(H-H^\top)/2$ for a matrix $H$ with independent standard-normal entries. Every step preserves orthogonality in exact arithmetic. This is a numerical approximation to the diffusion, not an exact Gibbs sampler at finite step size.

### 4.4 Experiment 1: Stochastic concentration

Reuse the same trained M3 model and initial endpoint matrices across all refinement methods.

| ID | Refinement method | Temperature |
|---|---|---|
| S1 | None (original Model A) | — |
| S2 | Deterministic energy descent | 0 |
| S3 | Langevin refinement | Constant $T>0$ |
| S4 | Annealed Langevin refinement | Decreasing $T_k$ |

Start with 20–50 refinement steps and test a small set of temperatures, e.g. $0.01$ and $0.1$, plus annealing from $0.1$ to $0.001$. Tune the step size, temperature and energy weight on validation data and report them. S2–S4 should use the same number of refinement steps and the same energy function. Additionally, initialize one small run from Haar noise without the learned model to demonstrate the stochastic dynamics independently of the flow-matching initialization.

Measure concentration **before projection**. Let $\mathcal S$ be the set of all signed permutation matrices (either determinant), and define

$$
d_{\mathrm{perm}}(Q)=\min_{S\in\mathcal S}\|Q-S\|_F,
\qquad C_\varepsilon=\Pr(d_{\mathrm{perm}}(Q)/\sqrt n\leq\varepsilon).
$$

For orthogonal $Q$, $d_{\mathrm{perm}}^2=2n-2\max_{P\in\mathcal P_n}\sum_{ij}P_{ij}|Q_{ij}|$, so the same Hungarian assignment computes this distance. On small graphs with enumerated valid correspondences, also measure distance to the set of signed **valid** permutations in $SO(n)$ (respecting the determinant constraint). Elsewhere, report the graph energy alongside the generic permutation distance.

**Metrics:** concentration rate at several fixed thresholds (e.g. $\varepsilon\in\{0.1,0.2,0.5\}$), permutation energy, graph energy, valid solution rate, solution coverage, orthogonality error and refinement time. Plot distributions of distances and energies before and after refinement.

**Research hypothesis:** low-temperature or annealed stochastic refinement can concentrate finite-time samples near valid permutations while maintaining orthogonality. Compare with deterministic refinement to isolate the effect of noise; improvement in validity or diversity is not guaranteed.

This extension answers Question 2 without implementing the full score-based diffusion Model B.

## 5. Question 3: Efficient Numerical Integration

### 5.1 Structure-preserving integration

For the learned ODE $\dot Q=Q\Omega_\theta(Q,c,t)$, compare the following one-step methods with $\Omega_k=\Omega_\theta(Q_k,c,t_k)$.

**Explicit Euler**

$$
Q_{k+1}=Q_k(I+h\Omega_k).
$$

If $Q_k$ is orthogonal, then $Q_{k+1}^\top Q_{k+1}=I+h^2\Omega_k^\top\Omega_k$. Hence standard Euler generally violates orthogonality.

**Exponential Euler**

$$
Q_{k+1}=Q_k\exp(h\Omega_k).
$$

This method preserves orthogonality and integrates the locally frozen generator exactly.

**Cayley integration**

$$
Q_{k+1}=Q_k C(h\Omega_k),\qquad
C(h\Omega)=\left(I-\tfrac h2\Omega\right)^{-1}
\left(I+\tfrac h2\Omega\right).
$$

For a skew-symmetric generator, $C(h\Omega)^\top C(h\Omega)=I$ and $C(h\Omega)=\exp(h\Omega)+O(h^3)$ for a fixed generator. Implement the inverse action using a linear solve. Both exponential Euler and start-of-step Cayley are generally first-order methods for the full state-dependent ODE. Their typical dense cost is $O(n^3)$; runtime differences must be measured.

### 5.2 Optional scalable variant: sparse Givens rotations

To investigate the scalability hint in the handout, write

$$
\Omega=\sum_{i\lt j}\omega_{ij}J_{ij},\qquad
J_{ij}=e_i e_j^\top-e_j e_i^\top.
$$

Approximate a matrix exponential using a product of plane rotations:

$$
\exp(h\Omega)\approx\prod_{i\lt j}\exp(h\omega_{ij}J_{ij}).
$$

Each factor is a Givens rotation and updates only two columns of $Q$. Retaining the $k$ largest independent entries of $\Omega$ gives a sparse generator and $k$ rotations. A fixed order of rotations makes the method reproducible.

The rotation application cost is $O(kn)$ rather than the typical $O(n^3)$ dense matrix exponential cost. This excludes dense network evaluation and Top-K selection, which still incur costs. The method also introduces splitting error and, for Top-K, truncation error. It preserves orthogonality but may sacrifice solution quality. Use it as a lightweight additional variant of the same integration experiment, not a separate trained model.

### 5.3 Experiment 2: Integration benchmark

Use the same trained M3 model and the same initial states for all integrators. Disable stochastic refinement for the main ODE comparison.

| ID | Integrator | Role |
|---|---|---|
| I1 | Explicit Euler | Non-geometric baseline |
| I2 | Exponential Euler | Original sampler |
| I3 | Cayley | Main proposed alternative |
| I4 (optional) | Full Givens splitting | Structure-preserving splitting |
| I5 (optional) | Top-K Givens splitting | Sparse integration |

Vary the number of steps $K\in\{5,10,20,50,100\}$. If using sparse Givens, retain 10%, 25%, 50% and 100% of the independent generator entries.

Use a fine-step exponential integration reference (e.g. 400 steps, checking stability against 800 steps on a subset). Compare terminal matrices before projection as well as final discrete solutions. Since Euler may leave the training manifold, its endpoint error includes the consequences of off-manifold model evaluations; its orthogonality error is part of the comparison.

**Metrics:** orthogonality error, terminal integration error, valid solution rate, per-sample runtime and accuracy–runtime trade-off. Report both integration-only time and end-to-end sampling time. Use warm-up runs, repeated timing and device synchronization where appropriate.

For a separate inexpensive numerical benchmark within this experiment, use random normalized skew-symmetric generators at $n=16,32,64,128$ with a known constant-generator solution. This isolates integrator accuracy and cost without training larger graph models.

**Research hypothesis:** Cayley integration provides a structure-preserving alternative to matrix exponentials with competitive solution quality; sparse Givens rotations may improve scalability when the discarded generator components are sufficiently small. Neither is assumed faster before benchmarking.

## 6. Data and Evaluation Protocol

### 6.1 Synthetic graph data

No external dataset is required. Generate undirected Erdős–Rényi graphs $A\sim G(n,p)$ without self-loops, sample $P$ uniformly from $\mathcal P_n$, and construct $B=PAP^\top$.

Start with $n=8$ and use $n=16$ as an optional scaling check. Use fixed-size models for each graph size. Split base graphs before constructing relabeled pairs to reduce leakage; keep the same split across all model variants.

For multi-solution evaluation, include a small set of symmetric graphs (e.g. cycle graphs) and enumerate their valid correspondences by brute force for small $n$ or an exact graph-isomorphism routine. If $P$ is sampled uniformly and independently of $A$, its conditional distribution given $(A,B)$ is uniform over the valid correspondences. To test this explicitly, include graph pairs with multiple valid training labels and reserve distinct held-out base graphs for testing. Avoid using test pairs to tune hyperparameters.

### 6.2 Suggested initial settings

These settings are starting points, not course requirements or validated hyperparameters.

| Parameter | Initial setting |
|---|---|
| Graph size | 8; optionally 16 |
| Edge probability | 0.5 |
| Train / validation / test pairs | 20,000 / 2,000 / 2,000 |
| MLP hidden width | 256 |
| MLP depth | 3 hidden layers |
| Batch size | 128 |
| Optimizer | AdamW |
| Learning rate | $10^{-3}$ |
| Training budget | 100 epochs maximum, validation-based checkpoint selection |
| Default integration steps | 50 |
| Random seeds | 3 |
| Samples per selected multi-solution condition | 1,000 |

Use a smaller dataset and fewer epochs for smoke tests. Precompute or cache geometry targets if matrix logarithms become a bottleneck. Check that sampled generators reconstruct the relative rotation and that interpolation endpoints match the signed targets.

### 6.3 Metrics

| Metric | Definition / interpretation |
|---|---|
| Flow matching loss | Mean squared generator error; use consistent normalization |
| Exact match accuracy | Fraction of predictions identical to the recorded label |
| Node matching accuracy | Fraction of correctly matched vertices relative to the recorded label |
| Valid solution rate | Fraction satisfying $B=\widehat P A\widehat P^\top$ |
| Discrete graph matching error | $\|B-\widehat P A\widehat P^\top\|_F^2$ |
| Solution coverage | Number of distinct valid outputs divided by number of valid solutions |
| Total variation distance | $\tfrac12\sum_P|\widehat p(P\mid c)-p^*(P\mid c)|$ |
| Concentration rate | Fraction of unprojected outputs within a fixed permutation-distance threshold |
| Orthogonality error | $\|Q^\top Q-I\|_F$ (report endpoint and optionally maximum over trajectory) |
| Integration error | $\|Q_1-Q_1^{\mathrm{ref}}\|_F$ before projection |
| Runtime | Per-sample and batch sampling time, on the same device |

For multi-solution graphs, exact label accuracy can underestimate actual correctness. Valid solution rate is the primary discrete quality metric. Compute total variation distance over all observed/target permutations, including probability assigned to invalid outputs. Report means and variability across independent training seeds where applicable.

As a simple external baseline, optionally compare a direct MLP predicting assignment scores followed by Hungarian decoding, and report an exact graph-isomorphism solver as a validity/runtime reference if available. The project is a study of generative dynamics, not a claim to outperform classical graph-isomorphism algorithms.

## 7. Proposed Repository Structure

```text
project/
├── README.md
├── requirements.txt
├── data.py            # graph generation and splits
├── geometry.py        # SO(n), logarithm, interpolation, discrete recovery
├── models.py          # direct, pure double-bracket, and hybrid generators
├── energy.py          # graph and permutation energy functions
├── integrators.py     # Euler, exponential, Cayley, Langevin, optional Givens
├── pipeline.py        # explicit training and sampling loops
├── metrics.py         # validity, distribution, concentration and timing metrics
├── experiments/
│   ├── expressivity.py
│   ├── stochastic.py
│   └── integration.py
├── tests/
└── results/
```

Use plain PyTorch, NumPy and SciPy; NetworkX is optional for graph enumeration and Matplotlib for plotting. Keep the model definitions independent of the training pipeline. The structure and dependencies above are proposed, not a description of an existing implementation.

## 8. Implementation Checklist

- [ ] Generate graph pairs and validate permutation labels.
- [ ] Implement Haar sampling on $SO(n)$, signed targets, skew matrix logarithm and geodesic interpolation.
- [ ] Test reconstruction, orthogonality, determinant preservation and Hungarian recovery.
- [ ] Train original Model A and evaluate discrete validity and multi-solution distributions.
- [ ] **Q1:** document the expressivity proof and run residual/spectrum ablations, including the loss lower bound.
- [ ] **Q2:** implement the energy function and Langevin refinement; measure pre-projection concentration and compare deterministic versus stochastic refinement.
- [ ] **Q3:** implement and compare Euler, exponential and Cayley integrators; add sparse Givens if feasible.
- [ ] Report controlled experimental results, runtime, limitations and failed hypotheses.

## 9. Expected Deliverables

| Course question | Theoretical answer | Experimental evidence |
|---|---|---|
| Q1: Probability-path expressivity | Tangent-space surjectivity, spectral conditions, continuity equation and regularity requirements | Generator ablation, structural loss bound, conditional distribution accuracy |
| Q2: Stochastic concentration | Orthogonal Langevin dynamics, zero-energy set and low-temperature Gibbs concentration | Finite-time concentration before projection, validity and diversity after projection |
| Q3: Efficient integration | Orthogonality preservation, local approximation and computational cost | Accuracy, stability and runtime benchmark across step sizes and matrix sizes |

The core contribution is a unified study of whether the flow can be represented, whether its stochastic extension can concentrate near combinatorial solutions, and how the dynamics can be integrated efficiently. All results are to be established by the proposed experiments; no empirical advantage is claimed in advance.

## References

- Course handout, *Machine Learning & High-Dimensional Data Mining: Projects List*, September 30, 2026, Problem 1, Sections 1.1–1.3 (primary source for the problem and original Model A).
- R. W. Brockett, “Dynamical systems that sort lists, diagonalize matrices and solve linear programming problems,” Proceedings of the 27th IEEE Conference on Decision and Control, 1988.
- R. T. Q. Chen and Y. Lipman, “Flow Matching on General Geometries,” ICLR, 2024 (background for manifold flow matching).

The signed-permutation convention, expressivity analysis, energy-guided refinement, and numerical benchmarks are proposed extensions or implementation choices, not additional requirements explicitly specified by the course handout.
