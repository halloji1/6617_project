# Double-Bracket Flow Matching for Combinatorial Optimization

Course project: **Machine Learning & High-Dimensional Data Mining — Problem 1, Model A**.

This project studies conditional generative models for combinatorial optimization on the orthogonal group. We use graph isomorphism as a controlled test problem, learn a double-bracket velocity field through flow matching, and recover discrete permutation matrices from continuous trajectories.

The project addresses three questions from the course handout:

1. Under which circumstances can a prescribed conditional probability path on an isospectral manifold be represented by a learned double-bracket vector field?
2. Can we design stochastic orthogonal dynamics whose terminal distribution concentrates near permutation matrices?
3. How can we efficiently integrate these dynamics while preserving their geometric structure?

We implement the original Model A, study its expressivity through ablation, and extend it with deterministic/stochastic energy-based refinement and structure-preserving numerical integration. The refinement and integration experiments reuse trained checkpoints.

The six-node experiments distinguish the contribution of the learned initializer from the best practical way to solve these small graph pairs. Model A followed by 200 energy-descent steps solves 84.31%, compared with 37.50% from a Haar start. A perturbed Hungarian start with the same refinement solves 97.72%. In the matched learned comparison with C+D features, the hybrid double-bracket model starts outperform Direct FM starts by 4.75 percentage points after refinement. Section 12 includes the second split and the fixed-checkpoint reproduction command.

- Mathematical background and Model A: Sections 1–2.
- Theory and experimental design for Questions 1–3: Sections 3–5.
- Data, implementation and learning diagnostics: Sections 6–10.
- Completed campaign results, recommended configuration and limitations: Section 11.
- Follow-up controls and reproduction commands: Section 12.

For a quick start, install the repository dependencies, run `python main.py`, and run `pytest -q`. The campaign reports contain the full reproduction commands.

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

### 3.4 Experiment 0: Model A and expressivity ablation (completed)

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

For each positive temperature the elliptic diffusion on the connected compact group approaches equilibrium. For a desired concentration level, choose a sufficiently low temperature and then let the diffusion mix at that temperature. The required mixing time can grow as temperature decreases.

#### Uniformity in the low-temperature equilibrium limit

For this energy the graph symmetries also determine the relative weights of the minima. Let $S_1,S_2\in\mathcal S_c$ be two valid signed lifts and set $W=S_1^\top S_2$. Then $W$ is a signed permutation in $SO(n)$ and $U=|W|$ is an automorphism of $A$, since $U=|S_1|^\top|S_2|$ and both permutations carry $A$ into $B$. Right multiplication by $W$ maps $S_1$ to $S_2$. It preserves the Haar measure, the Frobenius metric, and the energy because $M(QW)=M(Q)U$ and $UAU^\top=A$.

It follows that disjoint equal-radius balls around all minima have equal Gibbs mass. As $T\to0$, their union has mass tending to one. The signed minima therefore have equal limiting weights. Each valid permutation has $2^{n-1}$ signed lifts in $SO(n)$, and Hungarian assignment on $|Q|$ returns the same permutation throughout a sufficiently small ball around each lift. The projected equilibrium law converges to the uniform law over valid permutations.

This corrects the curvature-based claim in the archived campaign analysis. The isometries make the local energy profiles identical. The result takes the equilibrium limit at fixed temperature before taking $T\to0$. Finite-time annealing and the discretized sampler have their own empirical output distributions.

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

### 4.4 Experiment 1: Stochastic concentration (completed)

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

### 5.3 Experiment 2: Integration benchmark (completed)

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

Use fixed-size models for each graph size. The completed main experiments use $n=6$, with $n=4$ for initial diagnostics and a limited $n=8$ unique-solution diagnostic. Split base graphs by isomorphism class before constructing relabeled pairs, and keep the same split across comparable models. The main test set contains 512 pairs from 27 graph structures; an additional six-node split contains 30 test structures.

For multi-solution evaluation, include a small set of symmetric graphs (e.g. cycle graphs) and enumerate their valid correspondences by brute force for small $n$ or an exact graph-isomorphism routine. If $P$ is sampled uniformly and independently of $A$, its conditional distribution given $(A,B)$ is uniform over the valid correspondences. To test this explicitly, include graph pairs with multiple valid training labels and reserve distinct held-out base graphs for testing. Avoid using test pairs to tune hyperparameters.

### 6.2 Reference experimental configuration

The following is a summary of the recommended completed six-node configuration (`signed_targets/T1_C_fixed`). It is not a replacement for the saved run configuration.

| Parameter | Reference setting |
|---|---|
| Graph size | 6 |
| Conditioning | Structural matching cost C only (see Section 11.2) |
| Generator | Hybrid double-bracket + residual |
| Symmetric head input | X-conditioned |
| Target strategy | Fixed signed permutation |
| Spectrum | Distinct eigenvalues |
| MLP hidden width | 256 |
| Labels | Fresh random labels in each batch |
| Training budget | 3,000 epochs |
| Training seeds | 3 |
| Test set | 512 graph pairs / 27 graph structures |
| Learned-flow integration | 20 exponential Euler steps |
| Recommended optimization refinement | 200 deterministic energy-descent steps |

Use the run-level `config.json` for the exact optimizer, batch size, data generation parameters, energy normalization/weight, refinement step size, and random seeds. The original suggested budgets were exploratory, not the settings of the completed campaign. Use the smaller `main.py` example for smoke testing. Select new hyperparameters on validation data, not the legacy test set.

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

The completed experiments include non-learned Hungarian matching on structural cost C, random compatible assignments, Direct FM and an exact uniform sampler on small multi-solution graphs. A direct supervised assignment network and a general exact graph-isomorphism solver remain possible additional references. The project studies generative dynamics; exceeding the simple feature-matching baseline does not establish superiority over classical graph-isomorphism algorithms in general.

## 7. Repository Structure

```text
project/
├── README.md
├── requirements.txt
├── requirements-reproduce.txt
├── data.py            # graph generation and splits
├── geometry.py        # SO(n), logarithm, interpolation, discrete recovery
├── models.py          # direct, pure double-bracket, and hybrid generators
├── features.py        # graph matching features
├── losses.py          # flow matching and auxiliary losses
├── main.py            # minimal executable example
├── energy.py          # graph and permutation energy functions
├── integrators.py     # Euler, exponential, Cayley, Langevin, optional Givens
├── pipeline.py        # explicit training and sampling loops
├── metrics.py         # validity, distribution, concentration and timing metrics
├── experiments/
│   ├── train_research.py
│   ├── stochastic.py
│   ├── integration.py
│   ├── final_controls.py
│   └── ...             # diagnostic and campaign-specific scripts
├── tests/
└── results/
    ├── learning_diagnostics/
    ├── final_research/
    │   └── 20261203_223307/
    └── final_controls/
```

Use plain PyTorch, NumPy and SciPy; NetworkX is optional for graph enumeration and Matplotlib for plotting. Keep the model definitions independent of the training pipeline. The tree is a logical overview rather than an exhaustive listing of the current repository. Refer to the campaign analysis for exact script names and commands.

## 8. Implementation Checklist

- [x] Generate synthetic graph pairs and validate permutation labels.
- [x] Implement SO(n) sampling, signed targets, skew matrix logarithm and interpolation.
- [x] Test reconstruction, orthogonality, determinant preservation and Hungarian recovery.
- [x] Train Model A, diagnose weak graph conditioning and evaluate structural input features.
- [x] **Q1:** establish the expressivity results; run residual, spectral and sign-symmetry ablations.
- [x] **Q2:** implement deterministic and stochastic energy refinement; study concentration and multi-solution generation.
- [x] **Q3:** compare Euler, exponential, Cayley, full Givens and sparse Givens integration.
- [x] Preserve previous experimental results and save configurations, checkpoints, logs and summaries for the new campaign.
- [x] Complete the final controls and the frozen-checkpoint replay in Section 12.

## 9. Course Question Completion

| Course question | Theoretical answer | Completed empirical evidence |
|---|---|---|
| Q1: Probability-path expressivity | Tangent-space surjectivity, spectral conditions, continuity equation and equivariance | Direct/pure/hybrid ablations, repeated-spectrum error bound and sign-target experiments |
| Q2: Stochastic concentration | Orthogonal Langevin dynamics, zero-energy set and low-temperature Gibbs concentration | Deterministic and noisy refinement, temperature and mixing experiments, endpoint quality and solution distributions |
| Q3: Efficient integration | Orthogonality preservation, local approximation and computational cost | Step-size and runtime benchmarks, full/sparse Givens comparison |

Section 12 reports the controlled initializer comparisons and provides the replay commands for the frozen checkpoints.

## 10. Learning Diagnostics

This section records the first campaign (learning diagnostics), which preceded the course experiments in Sections 3–5. Keep these results as historical baselines.

**What was observed.** No implementation bug was found in the diagnostic checks. The original model barely responded to graph conditioning, consistent with its low matching scores. On the first four-node task, swapping in the wrong graphs changed its loss from 0.617 to 0.623 and its valid rate from 17.4% to 16.0%. Random guessing gets 16.9% there.

**What was checked.**

| Check | Result |
|---|---|
| Feed in the true generator | 100% correct |
| Learn one fixed graph pair (3 examples) | 92–94% valid from new starts |
| Loss on 64 fixed training paths | 0.91 down to 0.001 |

**What helped.** These are six-node graphs. No graph structure appears in both training and test. Each row is the mean and standard deviation over 3 seeds, on the same 512 test pairs (27 structures).

| Method | Valid on test |
|---|---|
| Random guess | 0.5% |
| Zero generator | 0.2% |
| Model A, original inputs | 1.2 ± 0.5% |
| + matching features C | 4.9 ± 0.9% |
| + C and the residual D | 4.7 ± 0.3% |
| + C, D and both extra losses | 5.9 ± 0.7% |
| + C, D, bracket head sees Q | 10.1 ± 0.4% |
| + C, D, double width | 15.5 ± 2.4% |
| Direct model, C, D, same size as the row above | 11.1 ± 1.1% |
| Model A, C, D, double width, twice as long | 29.3 ± 1.3% |
| Same, bracket head sees Q | 34.3 ± 2.0% |
| Same, original inputs | 1.8 ± 0.3% |
| **Hungarian matching on C, no learning** | **69.9%** |

All learned rows use new random labels in every batch. Without them, the "C and D" model gets 1.3%.

**Bottom line.** With matching features, a wider network and longer training, Model A learns to use the graphs, but it still loses to simple matching on C. This finding motivated the second campaign and its refinement experiments.

**Limits.** The initial eight-node unique-solution experiment achieved 0% valid solutions; this is not a general result for all eight-node settings. The 512 test pairs cover only 27 structures. The best model was still improving when training stopped.

Reproduce (about 1 hour on 8 cores; the plots also need `matplotlib`):

```bash
python experiments/diagnostics.py
python experiments/baselines.py
python experiments/model_comparison.py
python experiments/improvements.py
python experiments/summarize.py
```

Finished runs are skipped. **Do not delete or overwrite `results/learning_diagnostics/runs`.** These are historical commands. For a fresh reproduction, use an independent output directory or a separate working copy configured to write new results. Check the script options before running.

## 11. Final Research Campaign

**Campaign:** [`results/final_research/20261203_223307/`](results/final_research/20261203_223307/).

Start with [`analysis.md`](results/final_research/20261203_223307/analysis.md) for the detailed theory, experiment results and reproduction commands, and [`summary.csv`](results/final_research/20261203_223307/summary.csv) for the aggregate metrics. The campaign report records 102 completed runs (none failed), 38 training runs with checkpoints, and 59 passing tests. The 82 rows in the aggregate CSV summarize configurations and evaluation groups, not individual runs.

Unless stated otherwise, the tables below use the legacy six-node test set of 512 pairs from 27 graph structures. Learned results with three seeds are reported as mean ± between-seed standard deviation (in percentage points for validity). This variability does not capture uncertainty across underlying graph structures. Values are rounded from the campaign summary; additional observations explicitly identified as campaign-report findings require the associated run-level files for verification.

### 11.1 Main result: learned initialization for manifold optimization

The learned flow alone is a weak graph solver. Its endpoint is nevertheless a useful continuous starting state for energy-based refinement.

| Method | Valid solutions (%) | Signed permutation distance (lower is better) |
|---|---:|---:|
| Random orthogonal start, projected | 0.20 | 1.9065 |
| Random start + deterministic refinement | 37.50 | 0.6542 |
| Random start + stochastic refinement | 59.11 ± 2.15 | 1.2835 |
| Hungarian matching on C (no learning) | 69.92 | — |
| Model A (C-only, fixed sign) | 29.49 ± 1.55 | 0.8203 |
| Model A + feature mask | 69.92 ± 0.85 | — |
| **Model A + deterministic refinement** | **84.31 ± 0.69** | **0.1479** |
| Model A + stochastic refinement | 85.61 ± 1.19 | 0.6612 |

Deterministic refinement uses 200 steps in the main comparison (campaign report). Increasing random-start descent to 800 steps reaches only 38.7%, also reported in the detailed campaign rather than the aggregate CSV. With 200 steps, learned initialization improves validity by 46.81 percentage points relative to random initialization, and the complete learned-plus-refinement method exceeds the simple Hungarian-on-C baseline by 14.39 points.

The original comparisons motivated the matched controls in Section 12. On these six-node graphs, perturbing the Hungarian solution before refinement gives a stronger single-sample solver.

### 11.2 Graph conditioning and target selection

The structural input uses inexpensive graph-invariant node features. For an adjacency matrix $A$, let

$$
d=A\mathbf{1},\qquad F(A)=[d,Ad,A^2d].
$$

The structural matching cost and state-dependent mismatch are

$$
C_{ij}=\|F(B)_i-F(A)_j\|^2,\qquad
D(Q,A,B)=B-(Q\odot Q)A(Q\odot Q)^\top.
$$

Rows of C correspond to graph B, and columns to graph A. These are the conceptual feature definitions; see the saved configuration and `features.py` for actual normalization. C is the recommended input. D is an optional additional feature, not the residual generator $R_\theta$.

| Configuration | Valid solutions (%) | FM loss | Endpoint distance |
|---|---:|---:|---:|
| C-only, fixed sign (T1) | 29.49 ± 1.55 | 0.1926 | 0.8203 |
| C+D, fixed sign (T2) | 29.30 ± 1.28 | 0.1897 | 0.8130 |
| C-only, nearest sign (T3) | 6.45 ± 1.03 | 0.2017 | 1.5257 |
| C+D, nearest sign (T4) | 6.32 ± 0.98 | 0.2014 | 1.5973 |
| Q-conditioned bracket, C+D, fixed sign | 34.31 ± 2.00 | 0.1791 | 0.7389 |
| C-only, fixed sign, 6,000 epochs (one seed) | 40.63 | 0.1561 | 0.7205 |

The fixed-sign target is the convention in Section 2.1. The nearest-sign alternative chooses a diagonal sign matrix to minimize the chordal distance:

$$
D^*=\underset{D}{\arg\min}\;\|Q_0-PD\|_F^2,
\qquad D_{ii}\in\{-1,1\},\quad \det D=\det P.
$$

This is a change in the source-target coupling, not a change in the desired ordinary permutation label. The campaign reports paths approximately 26% shorter, but the matching rate falls to about 6%. Shorter individual paths therefore do not guarantee easier learning of the marginal velocity field. A more complex target-selection boundary is a possible explanation, not an established cause. Raw FM losses across target strategies should not be interpreted as directly comparable measures of learning quality.

Other findings:

- C-only and C+D perform similarly in the tested final configuration. Prefer C-only for simplicity.
- The Q-conditioned bracket head improves standalone matching but changes the original X-conditioned parameterization; its refinement performance remains untested in this campaign.
- The 6,000-epoch result is promising but based on one seed. Whether longer training improves the *refined* result enough to justify the cost is unknown.
- Feature masking increases validity without demonstrating additional learned ranking information. On the original split, hard-masked Model A and Hungarian on C both reach 69.92%; uniform random compatible assignment reaches 69.53%. On the new split, hard-masked Model A reaches 81.51%, versus 81.64% for Hungarian on C. The campaign also reports 35.3% versus 38.8% for learned versus random allowed assignments on ambiguous cases. Do not attribute the full mask-induced gain to the neural network.

### 11.3 Question 1 — expressivity and sign symmetry

The results below use fixed-sign targets and three training seeds. The distinct hybrid reference is T2, with C+D conditioning.

| Generator | Spectrum | Valid solutions (%) | FM loss |
|---|---|---:|---:|
| Direct FM | N/A | 25.07 ± 2.78 | 0.2131 |
| Pure double-bracket | Distinct | 6.51 ± 0.63 | 0.4363 |
| Pure double-bracket | Repeated | 3.65 ± 0.56 | 0.4260 |
| Hybrid Model A | Distinct | **29.30 ± 1.28** | **0.1897** |
| Hybrid Model A | Repeated | 26.11 ± 0.81 | 0.1953 |

The campaign reports that the repeated-spectrum pure model has blocked-direction error 0.2312, exactly the structural bound in the corresponding normalization. The residual can represent these missing directions. This concerns the generator on SO(n); the double-bracket operator still spans the tangent space of the isospectral orbit, as established in Section 3.

The X-conditioned pure bracket also obeys the sign equivariance in Section 3.1. Fixed-sign paths need not respect it. Nearest-sign coupling can respect this symmetry away from ties and problematic logarithm branches. In the nearest-sign experiment (one seed per row):

| Model | Spectrum | FM loss |
|---|---|---:|
| Pure double-bracket | Distinct | 0.2009 |
| Pure double-bracket | Repeated | 0.1925 |
| Hybrid | Repeated | 0.1952 |

The repeated-spectrum pure and hybrid losses are close under the same nearest-sign target distribution, supporting the importance of symmetry compatibility. However, their discrete success rates remain low, and these single-seed comparisons are preliminary. The observed advantage of hybrid over Direct FM under fixed-sign targets is empirical and specific to these configurations, not a theorem of superior learning or sample efficiency.

**Answer to Q1:** sufficiently regular positive probability paths on the compact isospectral orbit admit a double-bracket representation under the conditions in Section 3. On the lifted orthogonal group, spectral gaps and state-representation equivariance additionally restrict the generator. Pointwise expressivity is not a guarantee of successful finite-network learning.

### 11.4 Question 2 — energy refinement and conditional distributions

The deterministic and stochastic refinement procedures use the projected energy gradient in Section 4. The experimental energy convention described during the campaign uses size-normalized graph and permutation terms:

$$
E_c(Q)=\frac{1}{n^2}\|B-M(Q)AM(Q)^\top\|_F^2
+\beta\left(1-\frac1n\sum_{ij}Q_{ij}^4\right).
$$

These positive rescalings preserve the zero-energy set for positive $\beta$, but alter gradient and temperature scales. Use the exact saved run settings when reproducing results. With $G_c(Q)=\mathrm{skew}(Q^\top\nabla_Q E_c(Q))$, the deterministic update is $Q_{k+1}=Q_k\exp(-hG_c(Q_k))$; the stochastic update adds the skew Gaussian increment in Section 4.3.

The main results are in Section 11.1. Random-start noise improves projected validity from 37.50% to 59.11%. From the learned start, fixed-temperature noise gives 85.61% projected validity, with about 0.1% of continuous endpoints within unnormalized Frobenius distance 0.25 of a valid signed permutation. Deterministic descent gives 84.31% projected validity and about 84.31% within that radius. The fixed temperatures selected on validation for the three learned starts were 0.003, 0.001 and 0.003. The three-node mixing check at temperature 0.05 took about 150 time units to approach the reference mean energy from random starts.

#### Conditional distribution benchmark

The distribution benchmark uses 24 held-out graph structures, one condition per structure, and three seeds. Each method and seed uses 1,024 draws per condition. The target is uniform over all valid permutations for that condition. The table reports coverage across the 1,024 draws and total variation (TV) including invalid output probability. The 512-pair benchmark above summarizes single draws on a different set of conditions.

| Method | Valid (%) | Coverage (%) | TV distance |
|---|---:|---:|---:|
| Random permutations | 0.94 | 75.69 | 0.9906 |
| Uniform random compatible assignments | 57.11 | 98.61 | 0.4387 |
| Hungarian on C | 50.00 | 10.76 | 0.8924 |
| Model A | 31.22 | 99.19 | 0.6886 |
| Model A + feature mask | 57.16 | 99.19 | 0.4531 |
| **Model A + Langevin refinement** | **91.16** | **100.00** | **0.1211** |
| Exact uniform sampler | 100.00 | 100.00 | 0.0261 |

The exact sampler's empirical TV of 0.0261 is a finite-sample reference at 1,024 draws. Its value varies with draws and is not a lower bound for every empirical TV. Among valid outputs only, Model A and Model A with Langevin refinement have empirical TV of 0.0935 and 0.0571, respectively. The change in TV over all outputs also reflects the reduction in invalid probability.

**Answer to Q2:** orthogonal Langevin dynamics with the proposed energy concentrate around valid signed permutations at low-temperature equilibrium. Graph automorphisms give equal weights in that limit. The finite-time experiments measure projection validity, continuous concentration and distribution fidelity separately.

### 11.5 Question 3 — efficient, geometry-preserving integration

The following results use the same frozen T1 model and 20 learned-flow integration steps, without refinement.

| Integrator | Valid solutions (%) | Orthogonality error | Reported runtime (s) |
|---|---:|---:|---:|
| Euler | 29.69 | 8.60e-1 | 0.1511 |
| Exponential Euler | 29.49 | 9.02e-15 | 0.1662 |
| Cayley | 29.30 | 6.01e-15 | 0.1591 |
| Full Givens | 29.49 | 6.45e-15 | 0.1837 |
| Top-5 Givens | 21.35 | 3.81e-15 | 0.1700 |

The runtime column gives seconds per batch of 512 pairs. From 20 to 100 steps, exponential integration improves standalone validity from 29.49% to 30.21%. Full Givens and Cayley have comparable matching results. The untruncated schemes converge at first order. Euler's similar discrete score at 20 steps comes with a large violation of the orthogonality constraint.

Cayley gives a 1.04–1.08x speedup in the six-node learned-flow benchmark across 5–100 steps (roughly 4–7% less elapsed time). The campaign separately reports 3–3.5x acceleration in the isolated step benchmark on the tested machine. Dense Cayley and matrix exponential both have typical cubic cost. Section 12 covers the full 20-step learned flow plus 200-step refinement comparison.

Top-5 Givens reaches only 22.01% at 100 steps. Reducing step size while retaining a fixed sparse truncation does not generally recover the original dense flow: the truncation changes the vector field, even though orthogonality is preserved. This is a truncation-error limitation, not a claim that all sparse integrators fail to converge.

**Answer to Q3:** structure-preserving integrators maintain orthogonality at numerical precision and can preserve matching quality at moderate step counts. Cayley is a practical alternative to matrix exponentials, but actual speedup depends on matrix dimension, implementation and the fraction of time spent in the network. Sparse rotations require an accuracy-cost trade-off.

### 11.6 Recommended configurations

| Purpose | Configuration |
|---|---|
| Course reference | Original X-conditioned hybrid Model A, distinct spectrum, C-only inputs, fixed-sign targets, width 256, 3,000 epochs (`T1_C_fixed`) |
| Single-sample optimization | T1 followed by 200 steps of deterministic energy descent, then ordinary signed Hungarian projection (84.31% valid) |
| Stochastic generation | T1 followed by Langevin refinement; use the saved temperature/schedule for the relevant experiment (85.61% on the main benchmark; 91.16% on the separate multi-solution benchmark) |
| Integration alternative | Cayley in the learned flow and deterministic refinement, evaluated end to end in Section 12 |

The recommended optimization pipeline is

```text
Haar SO(n) initialization
    -> conditional double-bracket flow matching (20 steps)
    -> continuous learned endpoint
    -> deterministic manifold energy descent (200 steps)
    -> Hungarian projection on absolute matrix entries
    -> verify B = P A P^T
```

A stochastic refinement is an alternative for distributional generation. Do not substitute a feature mask, a Q-conditioned bracket, a longer training budget or a different temperature without explicitly recording the resulting variant. These defaults are research recommendations, not changes to the repository's original `main.py` default.

### 11.7 Limitations and reproducibility

- The main graph task is small ($n=6$). The original test set has 27 graph types, the new split 30, and pair-level or seed-level statistics do not fully capture structural generalization. The validation/test gap may largely reflect graph composition (campaign report); retain graph-level uncertainty estimates.
- The original eight-node unique-solution diagnostic failed. Scaling the final refined method remains open.
- Some sign-symmetry experiments and the 6,000-epoch configuration have only one seed. Do not interpret them as statistically robust findings.
- The follow-up compares classical and learned starts on both splits. The learned hybrid improves on Direct FM with matched conditioning and training budget. The perturbed Hungarian start has the highest validity among the tested refinement pipelines on both splits.
- The reported results do not establish superiority over exact graph matching, uniform sampling methods or all classical optimization baselines. Include computational budgets and runtimes in comparisons.
- The aggregate CSV does not contain all run-level configurations, path lengths, convergence curves, blocked-direction errors or mixing-time traces. Use the full campaign files to support those claims.

Preserve both completed campaigns:

```text
results/
├── learning_diagnostics/          # historical campaign; read-only
└── final_research/
    ├── 20261203_223307/           # completed campaign; read-only
    └── <new_campaign_id>/         # future work; independent outputs
```

Use the existing campaign's `analysis.md` for rerun and resume commands. The report records that the 74 previous files retained their fingerprints, all 59 tests passed, and original Model A outputs were unchanged with identical weights and inputs. These are reported checks, not a guarantee that future changes will preserve them.

## 12. Follow-up controls and reproducibility

### Equal refinement budget

Each column uses 512 test pairs and three frozen training seeds. The original split has 27 test structures and the resplit has 30. Every refined row uses the same normalized energy, 200 steps of size 1.0, permutation weight 0.1 and Hungarian recovery.

| Method | Original valid (%) | Resplit valid (%) |
|---|---:|---:|
| Hungarian on structural cost | 69.92 | 81.64 |
| Exact search within the compatibility mask | 100.00 | 100.00 |
| Haar + refinement | 37.50 | 33.98 |
| Model A (C) + refinement | 84.31 | 80.14 |
| SVD feature initialization + refinement | 83.79 | 88.87 |
| Perturbed Hungarian + refinement | 97.72 | 98.50 |
| Model A (C), Cayley in both stages | 84.18 | 80.14 |

The perturbed start takes the signed Hungarian solution and applies a skew-symmetric perturbation with validation-selected scale. The SVD start uses the determinant-corrected polar factor of an entrywise feature similarity matrix with validation-selected bandwidth. Descent alone leaves the unperturbed signed Hungarian solutions stationary, including the incorrect ones. At such a matrix the differential of $Q\mapsto Q\odot Q$ vanishes along all tangent directions. Perturbing the start lets the same energy descent recover 92.42% of the original-split pairs that Hungarian alone misses. Exact search in the mask checks an average of 2.08 complete assignments before finding its first valid solution on this split.

### Matched learned ablation and other checks

| Same features and training budget | Model A + refinement (%) | Direct FM + refinement (%) | Paired advantage in points (95% interval) |
|---|---:|---:|---:|
| Original split, C+D | 84.57 | 79.82 | 4.75 [2.04, 6.92] |
| Resplit, C | 80.14 | 76.50 | 3.65 [0.41, 6.55] |

The intervals resample entire graph structures and keep each paired comparison together across seeds. For the original split, the Q-conditioned hybrid improves from 34.31% before refinement to 86.59% after refinement. Its refined advantage over the matched X-conditioned hybrid is 2.02 points, with a paired interval of about [-0.07, 3.76]. The available 6,000-epoch checkpoint improves from 28.91% to 40.62% before refinement and from 83.59% to 89.06% after refinement compared with its 3,000-epoch counterpart. That comparison uses seed 0 only.

The resplit holds out graph structures within its own training and validation split. Of its 30 test structures, 21 appeared in the original training split, four in the original validation split and five in the original test split. The result checks sensitivity to reassignment of structures within the six-node benchmark. Eight-node refined performance and more seeds for longer training remain extensions.

### End-to-end timings and replay

Timings use one CPU thread, a warm-up and the median of three timed runs for each seed. The measured pipeline includes Haar generation or classical feature scoring, network inference where applicable, refinement and Hungarian decoding. The approximate matched-latency arm selects step counts using validation timings only. On the original split, the perturbed Hungarian pipeline reaches 97.72% in 0.361 seconds per 512-pair batch, compared with Model A's 84.31% in 0.367 seconds at the reference 200 steps. On the resplit the corresponding results are 98.50% in 0.361 seconds and 80.14% in 0.371 seconds.

Using Cayley in both stages reduces the Model A batch time from 0.367 seconds to 0.280 seconds on the original split and from 0.371 seconds to 0.280 seconds on the resplit. Validity changes by 0.13 percentage points on the original split and stays the same on the resplit. The largest observed Cayley orthogonality error across these runs is about `2.4e-14`. These timings describe the tested CPU and batch size.

The per-pair records include energies, generic signed permutation distance and distance to a valid signed permutation. The valid distance enforces determinant +1. To identify Hungarian failure cases, join the baseline and refined rows by seed and graph-pair ID. The summary tables include the resulting success rate on those cases.

Use Python 3.12. From the repository root, run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-reproduce.txt
python experiments/final_controls.py
python experiments/distribution.py --replay-archive
python -m pytest -q
```

The first command for experiments reproduces the original main validity table and evaluates the new controls. The second recomputes the multi-solution benchmark from the saved checkpoints and stochastic settings, and compares its draws to the archive. Each creates a fresh directory under `results/final_controls/`. The original campaign remains the source of the training checkpoints and published temperature sweep.

The follow-up [original summary](results/final_controls/20261204_172924/original_summary.csv), [resplit summary](results/final_controls/20261204_172924/resplit_summary.csv) and their paired tables provide the exact numbers. Each seed's `config.json` and `metadata.json` identify the source checkpoints and data fingerprints. `archive_replay.json` records the historical validity checks and the stochastic settings. `validation.json` records the initializer scale selections and timing calibration.

The recorded replay reproduced every original S1–S6 validity rate for all three seeds. All 576 arrays of sampled permutations matched the archive in the [distribution replay](results/final_controls/20261204_173204/manifest.json). The 63 tests and the four-node `main.py` demo passed in a clean Python 3.12.8 environment installed from the pinned requirements.

## References

- Course handout, *Machine Learning & High-Dimensional Data Mining: Projects List*, September 30, 2026, Problem 1, Sections 1.1–1.3 (primary source for the problem and original Model A).
- R. W. Brockett, “Dynamical systems that sort lists, diagonalize matrices and solve linear programming problems,” Proceedings of the 27th IEEE Conference on Decision and Control, 1988.
- R. T. Q. Chen and Y. Lipman, “Flow Matching on General Geometries,” ICLR, 2024 (background for manifold flow matching).

The signed-permutation convention, expressivity analysis, energy-guided refinement and numerical benchmarks are implemented research extensions or implementation choices, not additional requirements explicitly specified by the course handout.
