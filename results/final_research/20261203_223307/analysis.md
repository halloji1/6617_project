# Final research campaign: Double-Bracket Flow Matching

Campaign `20261203_223307`. Everything here was measured in this campaign. Six-node graphs, 512 test pairs, 3 seeds, unless a row says otherwise.

## The short answer

- **On its own, Model A loses to simple matching.** It solves about 30% of test pairs; simple matching on the node features solves 70%.
- **Inside the feature mask, Model A adds nothing.** With the mask, it gets 69.9%, the same as picking an allowed permutation at random (69.5%).
- **Model A is a good starting point for refinement.** Model A followed by 200 steps of energy descent solves 84.3%. That beats simple matching (69.9%), and also descent from a random start (37.5%, and only 38.7% with 800 steps).
- **Nearest-sign targets shorten paths by 26% but make learning much worse** (6% instead of 30%).
- **Training twice as long helps** (one seed): test 28.9% → 40.6%.
- **Questions 1–3** each have a proof or derivation below, plus the experiment that checks it.

## A. Summary table

Valid solutions on the 512 test pairs. "±" is the spread across 3 seeds.

### Learned models (trained in this campaign)

| Run | Model | Inputs | Target sign | Params | Test valid | Validation valid | Test loss / zero loss |
|---|---|---|---|---|---|---|---|
| T1 (chosen) | original Model A | C | fixed | 356k | 29.5 ± 1.6% | 45.7% | 0.330 |
| T2 | original Model A | C, D | fixed | 375k | 29.3 ± 1.3% | 45.2% | 0.325 |
| T3 | original Model A | C | nearest | 356k | 6.4 ± 1.0% | 8.2% | 0.636 |
| T4 | original Model A | C, D | nearest | 375k | 6.3 ± 1.0% | 9.2% | 0.635 |
| old best (retrained) | modified: bracket sees Q | C, D | fixed | 375k | 34.3 ± 2.0% | 50.1% | 0.307 |
| E1 | direct | C, D | fixed | 374k | 25.1 ± 2.8% | 39.5% | 0.365 |
| E2 | pure bracket, distinct | C, D | fixed | 374k | 6.5 ± 0.6% | 9.4% | 0.747 |
| E4 | pure bracket, repeated | C, D | fixed | 374k | 3.6 ± 0.6% | 4.0% | 0.730 |
| E5 | hybrid, repeated | C, D | fixed | 375k | 26.1 ± 0.8% | 39.7% | 0.335 |
| T1, 6000 epochs (1 seed) | original Model A | C | fixed | 356k | 40.6% | 55.9% | 0.267 |
| New split: T1 | original Model A | C | fixed | 356k | 29.8 ± 3.5% | 30.9% | 0.325 |
| New split: direct | direct | C | fixed | 357k | 24.9 ± 1.0% | 25.5% | 0.372 |

- **C** is the structural cost between nodes. **D** is the current mismatch.
- The last column divides the loss by the loss of always predicting zero for the same targets. Use it to compare runs with different target signs; the raw losses aren't comparable.
- The retrained old model matches the first campaign exactly: same test scores and the same loss for seed 0.

### Recovery and refinement, on the T1 checkpoints

| Method | Test valid |
|---|---|
| Random permutation | 0.5% |
| P1: Hungarian on C, no learning | 69.9% |
| P2: random scores + mask | 71.2 ± 1.5% |
| P3: random allowed permutation | 69.5 ± 0.5% |
| P4: Model A, plain recovery | 29.5 ± 1.6% |
| P5: Model A, soft use of C (γ=5) | 48.2 ± 2.1% |
| P6: Model A + mask | 69.9 ± 0.9% |
| S5: Model A + 200 descent steps | **84.3 ± 0.7%** |
| S6: Model A + 200 noisy steps | **85.6 ± 1.2%** |
| S2: random start + 200 descent steps | 37.5% |
| S3: random start + 200 noisy steps | 59.1 ± 2.2% |
| Exact search inside the mask | 100% (15.3 candidates per pair on average) |

The full table, with run IDs and per-seed values, is in `summary.csv`. Every number above is in `tables.json`.

## B. Did the model improvements work?

### Graph-aware recovery (section 5)

- **The mask helps the model a lot,** from 29.5% to 69.9%. Every true isomorphism survives the mask; the test `test_mask_keeps_every_isomorphism` checks this. The node features are integers, so the mask is an exact comparison with no tolerance.
- **The model's scores add nothing inside the mask.**
  - On the 238 test pairs where the mask leaves more than one choice, Model A + mask scores 35.3%. A uniformly random allowed permutation has an exact expected score of 38.8% on the same pairs.
  - On the 154 pairs simple matching fails: Model A + mask 30.3%, random allowed permutation 31.6%.
  - The new split shows the same: Model A + mask 81.5%, simple matching 81.6%.
- **The soft version is weaker,** at 48.2%. Validation always chose γ=5, the largest value offered, which pushes it toward the hard mask.

### Nearest-sign targets (section 6)

| Measure (six nodes, 20,000 samples) | Fixed sign | Nearest sign |
|---|---|---|
| Average path length | 4.55 | 3.35 |
| Average chordal distance | 3.45 | 2.83 |
| Rotations close to the numerical trouble spot (angle above 0.9π) | 47% | 4% |
| Logarithm rejections | 0 | 0 |

- **Paths are shorter, but learning is much worse.** Test valid fell from 29.5% to 6.4%. The model removes only 36% of the zero-predictor loss, instead of 67%.
- **Likely cause:** with nearest signs, the target generator jumps whenever a sign choice flips. An ordinary network has to learn all 32 sign cases separately. This is a hypothesis; I didn't test it directly.
- **Chordal nearest is not always geodesic nearest.** For n=6 it picks the shortest-path sign 73% of the time; for n=4, 93%.
- **The answer distribution is unchanged.** Nearest-sign selection uses only Q0 and P, so which permutation is the answer stays the same. Only the signs change.

### C only versus C and D

- **C alone is enough.** Validation 45.7% (C) vs 45.2% (C and D); test 29.5% vs 29.3%.
- So I chose C only, since it's the simpler model.

### Longer training

- **One seed, 6,000 epochs:** validation 48.0% → 55.9%, test 28.9% → 40.6%.
- **Validation loss** at epochs 1,000 through 6,000: 0.284, 0.201, 0.177, 0.159, 0.150, 0.146. It was still falling.
- So longer training is justified. It needs three seeds before it's a firm result.

### Why validation looked better than test (section 4.1)

| Split | Graph structures | Average correct answers per pair | Share of the 5 largest structures | T1 score (pair level) | T1 score (structure level) |
|---|---|---|---|---|---|
| Validation | 18 | 4.4 | 56% | 45.7% [33%, 58%] | 43.8% [31%, 56%] |
| Test | 27 | 3.5 | 43% | 29.5% [22%, 38%] | 32.9% [23%, 43%] |

- Brackets are 95% intervals from resampling whole graph structures.
- **The intervals overlap,** so the gap is mostly explained by the small number of structures.
- **Pairs with more correct answers are easier.** On test: 23.9% with 1–2 answers, 35.5% with 3–8, and 44.4% with 9 or more.

### What "fresh labels" means (section 4.3)

- **Mechanism:** `data.relabel` draws a new random relabeling S and a new permutation P for every pair in every batch. It then sets A ← SAS^T and B ← PAP^T.
- **So each batch has a new labeled pair from the same graph structure.** It isn't resampling P for a fixed pair, and it isn't generating new graphs.
- **Effect on the target:** P is uniform and independent of A, so given (A, B), the correct P is uniform over all valid permutations.

## C. Question 1: when can a double-bracket field carry a probability path?

### Setup

Write $S = Q^\top N Q$ for a symmetric matrix $N$. Because $\Lambda$ is diagonal,

$$
[S,\Lambda]_{ij} = (\lambda_j - \lambda_i)\, S_{ij}.
$$

So each entry of the generator is one entry of $S$, scaled by a gap between two eigenvalues.

### Result 1: distinct eigenvalues reach every direction

Take any skew-symmetric $\Omega$. Set $S_{ij} = \Omega_{ij}/(\lambda_j-\lambda_i)$ for $i \ne j$ and $S_{ii}=0$.

- $S$ is symmetric, because both $\Omega$ and the gap change sign when $i$ and $j$ swap.
- $N = Q S Q^\top$ is then a symmetric matrix with $[Q^\top N Q,\Lambda] = \Omega$.

So at any single state $Q$, the bracket can produce any generator. The test `test_bracket_formulas` confirms this for $n=6$: the bracket has rank 15, which is all of $\mathfrak{so}(6)$.

### Result 2: repeated eigenvalues block some directions

If $\lambda_i = \lambda_j$, entry $(i,j)$ of the bracket is always 0, whatever $N$ is.

- With multiplicities $m_1,\dots,m_s$, the bracket reaches $\tfrac{n(n-1)}{2} - \sum_a \tfrac{m_a(m_a-1)}{2}$ dimensions.
- For our repeated spectrum $(0,0,0,1,1,1)$ that is $15 - 3 - 3 = 9$. The test confirms rank 9.

### Result 3: the blocked directions do not move $X$

A blocked direction is a generator $\Omega$ that only mixes eigenvectors with equal eigenvalues. Then $\Omega$ commutes with $\Lambda$, so

$$
\dot X = Q[\Omega,\Lambda]Q^\top = 0.
$$

The blocked directions turn $Q$ but leave $X = Q\Lambda Q^\top$ fixed.

### Result 4: on the isospectral manifold nothing is blocked

On the manifold of matrices $X$, a tangent vector has the form $V = Q V' Q^\top$, where $V'_{ij}=0$ whenever $\lambda_i=\lambda_j$. The double-bracket field gives

$$
\bigl(Q^\top [X,[X,N]]\, Q\bigr)_{ij} = (\lambda_i-\lambda_j)^2\, S_{ij}.
$$

Choose $S_{ij} = V'_{ij}/(\lambda_i-\lambda_j)^2$ where the eigenvalues differ, and 0 elsewhere. That gives $[X,[X,N]] = V$.

So on the manifold of $X$, the double-bracket field reaches every tangent direction, even with repeated eigenvalues. The only directions it misses (Result 2) are the ones that do not change $X$ (Result 3).

### Result 5: from single directions to whole probability paths

Suppose a density path $\rho_t$ on the manifold is smooth and strictly positive. Solve

$$
-\operatorname{div}_{\mathcal M}(\rho_t \nabla_{\mathcal M}\phi_t) = \partial_t \rho_t .
$$

- The right side integrates to 0, because total probability stays 1. So this elliptic equation has a solution $\phi_t$ on the compact, connected manifold.
- Then $v_t = \nabla_{\mathcal M}\phi_t$ satisfies the continuity equation $\partial_t\rho_t + \operatorname{div}_{\mathcal M}(\rho_t v_t)=0$.
- By Result 4, each $v_t(X)$ equals $[X,[X,N_t(X)]]$ for some symmetric $N_t(X)$. The choice in Result 4 is linear in $V$ with fixed gaps, so $N_t$ is as smooth as $v_t$.

These are sufficient conditions, not a guarantee in general.

- **What the conditions need:** a smooth, strictly positive density. A path that ends exactly on finitely many permutation matrices breaks this, because a density cannot collapse onto points. That is why recovery uses a separate Hungarian step.
- **Small gaps:** dividing by $(\lambda_i-\lambda_j)^2$ makes $N$ large when two eigenvalues are close. Large targets are harder to learn.

### Four kinds of "expressive"

1. **Pointwise.** At one $Q$, can the bracket give any generator? Yes for distinct eigenvalues (Result 1).
2. **Global vector fields.** Can one smooth function $N(\cdot)$ give a whole field? On the $X$ manifold, yes (Result 4). On $SO(n)$ it depends on what $N$ sees; see below.
3. **Probability paths.** Can a field move density along a given path? Yes, under the conditions of Result 5.
4. **Finite networks.** Can a trained MLP get close? Not covered by any of the above, so it has to be tested.

### The extra limit when $N$ sees only $X$

Let $D$ be a diagonal sign matrix, so $D\Lambda D = \Lambda$. Then $Q$ and $QD$ give the same $X$, so an $X$-conditioned head gives them the same $N$. That forces

$$
\Omega(QD) = D\,\Omega(Q)\,D .
$$

With distinct eigenvalues, an $X$-conditioned pure bracket cannot tell $Q$ from $QD$, even though it can reach any direction at each point.

Whether this matters depends on the targets.

- **Fixed-sign targets** do not follow this rule. If $Q_0 \to Q_0 D$, the target $\widetilde P$ stays the same.
- **Nearest-sign targets** do follow it. If $Q_0 \to Q_0D$ with $\det D = 1$, the nearest target becomes $\widetilde P D$, so $\Omega \to D\Omega D$. The test `test_nearest_sign_paths_follow_sign_changes` checks this.


### Experiments for Question 1

| Model (fixed sign, C and D, about 375k parameters) | Test valid | Test loss | Loss in blocked entries | Bound |
|---|---|---|---|---|
| E1 direct | 25.1% | 0.213 | 0.086 | – |
| E2 pure bracket, distinct | 6.5% | 0.436 | 0.209 | – |
| E3 hybrid, distinct (T2) | 29.3% | 0.190 | 0.078 | – |
| E4 pure bracket, repeated | 3.6% | 0.426 | **0.2312** | **0.2312** |
| E5 hybrid, repeated | 26.1% | 0.195 | 0.082 | – |

"Blocked entries" means the $(i,j)$ pairs with $\lambda_i = \lambda_j$ in the repeated spectrum $(0,0,0,1,1,1)$. All losses are divided by $n^2$, like the training loss.

- **The bound holds exactly for E4.** E4 outputs zero in the blocked entries, so its error there equals the bound, and its total loss (0.426) is above it on every split and seed.
- **The residual term fixes the blocked directions.** E5 brings the blocked-entry error down to 0.082. Its score (26.1%) is close to the distinct hybrid's (29.3%).
- **With fixed-sign targets, the pure bracket fails even with distinct eigenvalues** (6.5%). That's the X-only limit above: fixed-sign targets don't follow $\Omega(QD)=D\Omega(Q)D$, so an X-conditioned bracket can't fit them.
- **With nearest-sign targets, that problem disappears, as the theory predicts.** The pure bracket matches the hybrid's loss (0.201 vs 0.201; 1 seed for the bracket, 3 for the hybrid). Valid rates are low for both, because nearest-sign targets hurt every model.
- **Direct versus hybrid at the same size:** the hybrid wins on the old split (29.3% vs 25.1%) and on the new one (29.8% vs 24.9%).
- **Bottom line:** reaching every direction at each point doesn't mean the model learns well. What the bracket head can see (X or Q), and whether the targets share the bracket's symmetry, mattered more in these runs.

## D. Question 2: noisy dynamics that gather near permutations
### The energy

Let $M(Q) = Q \odot Q$, which squares every entry of $Q$. Each row and column of $M$ sums to 1 when $Q$ is orthogonal.

$$
E_{\text{graph}} = \tfrac{1}{n^2}\|B - M A M^\top\|_F^2,
\qquad
E_{\text{perm}} = 1 - \tfrac1n \sum_{ij} Q_{ij}^4,
\qquad
E = E_{\text{graph}} + \beta E_{\text{perm}}.
$$

### Claim: for isomorphic graphs and $\beta>0$, the lowest-energy states are exactly the valid signed permutations

1. **Both parts are never negative.** $E_{\text{graph}}$ is a squared norm. For $E_{\text{perm}}$, each row of $Q$ has $\sum_j Q_{ij}^2 = 1$, so $\sum_j Q_{ij}^4 \le (\sum_j Q_{ij}^2)^2 = 1$. Summing over rows gives $\sum_{ij}Q_{ij}^4 \le n$.
2. **$E_{\text{perm}} = 0$ exactly at signed permutations.** Equality in step 1 needs every row to have a single nonzero entry, which is then $\pm1$.
3. **At a signed permutation $S$, $E_{\text{graph}} = 0$ exactly when $|S|$ is valid.** Here $M(S) = |S|$, so $E_{\text{graph}} = \|B - |S| A |S|^\top\|^2/n^2$.
4. **The value 0 is reached.** The graphs are isomorphic, so a valid $P$ exists, and some sign choice puts $PD$ in $SO(n)$.

So the minimum is 0, reached exactly at $\{PD \in SO(n) : P \text{ valid}\}$. The $\beta$ term is needed: with $\beta = 0$, any doubly stochastic $M$ that matches the graphs also has zero energy.

### The dynamics

The Riemannian gradient on $SO(n)$, written in the body frame, is $G(Q) = \operatorname{skew}(Q^\top \nabla_Q E)$. This is the steepest-descent direction for the metric $\langle U,V\rangle = \operatorname{tr}(U^\top V)$. The test `test_projected_gradient_matches_finite_differences` checks it against finite differences.

The continuous Langevin dynamics is

$$
dQ = Q\bigl(-G(Q)\,dt + \sqrt{2T}\, dW\bigr),
$$

where $dW$ is Brownian motion in $\mathfrak{so}(n)$, built from the orthonormal basis $(e_ie_j^\top - e_je_i^\top)/\sqrt2$. This motion has generator $T\Delta - \langle \nabla E, \nabla\cdot\rangle$, with $\Delta$ the Laplacian of the same metric. So its stationary law, relative to the uniform (Haar) measure, is

$$
\pi_T(Q) \propto \exp(-E(Q)/T).
$$

The code takes steps $Q \leftarrow Q\exp(-hG + \sqrt{2Th}\,Z)$ with $Z$ drawn from that basis. Each step multiplies by a rotation, so $Q$ stays orthogonal with determinant $+1$.

### Why $\pi_T$ gathers near the minimizers as $T \to 0$

Let $U$ be any open neighborhood of the minimizers.

- $SO(n)$ is compact and $E$ is continuous, so outside $U$ the energy is at least some $\delta > 0$.
- Inside the smaller set where $E < \delta/2$, Haar measure gives positive mass $m$.
- So $\pi_T(\text{outside } U) \le e^{-\delta/T} / (m\, e^{-\delta/(2T)}) = e^{-\delta/(2T)}/m \to 0$.

### What this does and does not promise

- **Stationary versus finite time.** The result is about $\pi_T$, the law after infinitely long running. A run of 200 steps may not get there.
- **Mixing time.** At low $T$, escaping a local minimum takes roughly $e^{\text{barrier}/T}$ time. Even on a three-node graph, random starts needed time 100–150 to match the right average at $T=0.05$ (see the mixing check).
- **Discretization.** A finite step $h$ changes the stationary law slightly.
- **Uniform over solutions?** All valid signed permutations have energy 0. But at small $T$ the law near each one also depends on the curvature of the energy there, so the share each solution gets is not exactly equal.
- **Learned drift.** Adding Model A's drift is a different process. The Gibbs result does not apply to it, so for Model A endpoints we only use refinement after the flow ends.


### Experiments for Question 2

Refinement runs for 200 steps of size 1.0 with $\beta=0.1$. The step size, $\beta$ and temperature were chosen on validation pairs, separately for each start type.

| Group | Start | Refinement | Test valid | Within 0.25 of a signed permutation | Within 0.25 of a valid one | Graph energy |
|---|---|---|---|---|---|---|
| S1 | random | none | 0.2% | 0% | 0% | 0.238 |
| S2 | random | descent | 37.5% | 37.3% | 37.3% | 0.048 |
| S3 | random | noisy, T=0.01 | 59.1% | 0% | 0% | 0.069 |
| S4 | Model A | none | 29.5% | 17.0% | 7.2% | 0.164 |
| S5 | Model A | descent | 84.3% | 84.3% | 84.3% | 0.013 |
| S6 | Model A | noisy, T=0.003 | 85.6% | 0.1% | 0.1% | 0.016 |

What this shows:

- **Plain descent gathers exactly on solutions.** Every S5 endpoint within 0.25 of a signed permutation is next to a valid one. The remaining 16% sit near invalid states, which are local minima.
- **Noise at a fixed temperature keeps states spread out.** With S3 and S6, the endpoints stay about 0.66 away from a permutation. Even so, Hungarian recovery picks the right basin more often (S3 59.1% vs S2 37.5%), because the noise helps escape bad minima.
- **Annealing gets the best of both.** It lowers the temperature to 1/100 of its starting value. The temperature plot shows that, from a random start, annealing from T=0.03 puts 56% of states within 0.5 of a permutation, against 37% for plain descent. At a fixed temperature of 0.003 or more, almost no states end up that close. This sweep used test pairs and is shown only as a trend; it wasn't used to choose anything.
- **Model A adds the most here.** From a Model A start, descent reaches 84.3%. From a random start, descent reaches only 37.5%, and still only 38.7% after 800 steps. The Model A start costs 20 network calls more.
- **Mixing is slow, as the theory warns.** On a three-node graph at T=0.05, random starts reach the exact average energy (0.081) only around time 150. Chains started from the correct distribution stay on it from the beginning (`stochastic/mixing_check`). At T=0.02, random starts are still at 0.103 versus 0.030 at time 150.
- **Every refined state stays orthogonal** to within $5\times10^{-14}$, with determinant +1.

## E. Question 3: how to integrate orthogonal dynamics
### The four steps

| Method | Step | Stays orthogonal? | Local error, fixed $\Omega$ |
|---|---|---|---|
| Euler | $Q(I + h\Omega)$ | No: $Q^\top Q$ becomes $I - h^2\Omega^2$ | $O(h^2)$ |
| Exponential | $Q\exp(h\Omega)$ | Yes | exact |
| Cayley | $Q(I - h\Omega/2)^{-1}(I + h\Omega/2)$ | Yes: the Cayley map of a skew matrix is orthogonal | $O(h^3)$ |
| Givens | product of plane rotations $\exp(h\omega_{ij}E_{ij})$ | Yes: each factor is a rotation | $O(h^2)$, because the factors do not commute |

### Points to keep apart

- **Local versus global order.** "Local error" means one step with a fixed generator. With a learned, state-dependent $\Omega(Q,t)$, all of these schemes are first-order methods: the generator is frozen during each step, which costs $O(h^2)$ per step and $O(h)$ in total.
- **Cost.** Exponential and Cayley both cost about $O(n^3)$ per step for dense matrices. Cayley avoids the scaling and squaring inside `matrix_exp`, but it is not asymptotically cheaper.
- **Givens.** Each rotation touches only 2 columns, so it costs $O(n)$. A full sweep is $O(n^3)$ in total, while keeping only the top $k$ entries costs $O(kn)$, plus the cost of finding them. In this code the rotations run in a Python loop, so their timings include loop overhead.

### Experiments for Question 3

#### End to end, with the trained T1 model

- The network runs in float64 here, so rounding doesn't hide integration error.
- The reference solution is 1,600 exponential steps. Its distance from the 800-step solution has a median of 0.0017.

| Method | Steps | Test valid | Median error | Max orthogonality error | Seconds per 512 pairs |
|---|---|---|---|---|---|
| Euler | 20 | 29.7% | 0.333 | 0.86 | 0.15 |
| Exponential | 20 | 29.5% | 0.158 | 9e-15 | 0.17 |
| Cayley | 20 | 29.3% | 0.160 | 6e-15 | 0.16 |
| Givens, full | 20 | 29.5% | 0.168 | 6e-15 | 0.18 |
| Givens, top 5 of 15 | 20 | 21.4% | 1.14 | 4e-15 | 0.17 |
| Exponential | 100 | 30.2% | 0.027 | 2.5e-14 | 0.82 |
| Cayley | 100 | 30.2% | 0.027 | 1.3e-14 | 0.79 |

- **Exponential, Cayley and full Givens converge at first order:** doubling the steps halves the error. That fits the global analysis, since the generator is frozen within each step.
- **Euler drifts off the group.** Its orthogonality error is 0.86 at 20 steps. Its valid rate looks fine only because Hungarian recovery ignores the drift.
- **Top-k Givens never converges.** It drops the smaller entries at every step, so its error stays near 1.1 even at 100 steps.
- **Most of the time goes to the network.** At six nodes, total time is nearly the same for every method, so the choice of step barely matters for speed.
- **20 steps is enough for matching.** Going from 20 to 100 steps raises the valid rate by less than 1 point.

#### One step on its own, random matrices, one thread

| n | Exponential (ms) | Cayley (ms) | Givens full (ms) | Givens top 10% (ms) | Error of top 10% | Time to find the top 10% (ms) |
|---|---|---|---|---|---|---|
| 8 | 0.0067 | 0.0022 | 0.066 | 0.0095 | 0.037 | 0.0006 |
| 32 | 0.035 | 0.011 | 1.23 | 0.133 | 0.037 | 0.005 |
| 128 | 0.62 | 0.18 | 22.9 | 2.51 | 0.037 | 0.147 |

- **Cayley was about 3–3.5 times faster than the exponential** at every size on this CPU. Both still grow like $n^3$; Cayley just avoids the extra work inside `matrix_exp`.
- **Givens is slow here because each rotation runs in a Python loop.** Its error comes only from the order of the rotations: about $10^{-4}$ for a full sweep with $\|h\Omega\| = 0.05$.
- **Top-k Givens trades accuracy for speed.** It errs by about 0.037 per step at every size, from the entries it drops. Finding the top entries is cheap compared with applying the rotations.

## Spread of answers over valid solutions (section 10)

### Setup

- **Graphs:** 24 test pairs with 2 to 24 correct answers, one pair per graph structure. On average, a pair has 6.3 correct answers.
- **Samples:** 1,024 per pair and method, using the T1 checkpoints with 3 seeds.
- **Target:** uniform over the valid permutations. Fresh labels make this the correct target (section B).
- **TV:** total variation distance over all permutations, invalid ones included. Lower is better.

### Results

| Method | Single-sample valid | Best of 4 | Best of 16 | Share of answers found in 64 samples | TV | TV, valid samples only |
|---|---|---|---|---|---|---|
| Perfect uniform sampler | 100% | 100% | 100% | 99.8% | 0.026 | 0.026 |
| Random permutation | 0.9% | 3.7% | 13.7% | 8.9% | 0.991 | 0.315 |
| Random allowed permutation | 57.1% | 80.4% | 93.5% | 87.9% | 0.439 | 0.055 |
| Random scores + mask | 56.8% | 79.8% | 94.3% | 88.2% | 0.441 | 0.057 |
| Hungarian on C | 50.0% | 50.0% | 50.0% | 10.8% | 0.892 | 0.785 |
| Model A | 31.2% | 64.8% | 91.1% | 84.2% | 0.689 | 0.093 |
| Model A + mask | 57.2% | 80.3% | 94.2% | 88.0% | 0.453 | 0.086 |
| Model A + noisy refinement | **91.2%** | **99.9%** | **100%** | **99.7%** | **0.121** | 0.057 |

- **The perfect sampler row shows the floor.** With 1,024 samples, even an exact uniform sampler has TV 0.026. Only results above that floor are errors.
- **Best of K** picks, among K samples, the one with the lowest graph error. It never uses the true answer. It finds a solution exactly when the block of K contains one.

### What it shows

- **Among valid samples, the model's answers are close to uniform** (TV 0.093). It finds about as many different answers as random sampling.
- **Its overall TV is high (0.689)** because most of its samples are invalid.
- **Refinement fixes most of that.** It reaches 91% valid and TV 0.121 while keeping the spread (TV 0.057 among valid samples).
- **Hungarian on C always returns the same answer,** so it can't cover multiple solutions.

## F. Recommended model

- **Simplest version with useful results:** original Model A (the bracket head sees X), with input C only, fixed-sign targets, width 256, fresh labels, and 3,000 epochs (run T1).
  - Followed by **200 steps of energy descent**, it solves 84.3% of test pairs.
  - With noisy refinement instead, it gets 91% single-sample valid on the multi-solution pairs, with a nearly uniform spread of answers.
- **The modified version (the bracket head sees Q) scores a few points higher before refinement:** 34.3% vs 29.5% on test, and 50.1% vs 45.7% on validation. It changes the original model, so I report it separately. I did not test it with refinement.
- **Without refinement, Model A doesn't beat simple matching.** On its own it gets 29.5%; with the mask, 69.9%, which equals simple matching.
- **Where the improvement comes from:**
  - Better graph inputs (C), carried over from the first campaign.
  - More training: 6,000 epochs helped on one seed.
  - Above all, using Model A as the start for energy refinement.
  - Not from new parameterizations or target choices: nearest signs hurt, D didn't help, and the soft use of C was weaker than the mask.

## G. Limitations

### Negative results

- **Nearest-sign targets:** 6% valid instead of 30%.
- **Inside the mask, the learned scores add nothing** on either split.
- **The soft use of C is weaker than the hard mask,** and the γ chosen on validation sat at the edge of the range offered.
- **Pure double-bracket models fail with fixed-sign targets** (3.6–6.5%).
- **Fixed-temperature noise doesn't gather states near permutations within 200 steps.**

### Not done, or only partly done

- **One seed only:** the 6,000-epoch run, and the nearest-sign versions of E1, E2, E4 and E5. The 6,000-epoch result needs three seeds before anyone relies on it.
- **Untested combinations:**
  - refinement with the modified (Q) model;
  - the mask applied after refinement;
  - refinement starting from the Hungarian-on-C answer.

### Data

- **Six nodes only.** The test set has 512 pairs but only 27 graph structures, and validation has 18.
- **The new split isn't fully independent.** It uses new graph-to-split assignments (`seed_data=1`), so its test structures are new to those models. But the settings were picked earlier using the old split, and six-node graphs have only 156 structures, so a truly unseen set isn't possible.
- **The original test set has been used many times.** Treat it as a legacy benchmark.

### Compute and timing

- Each training run took 13–25 minutes on one CPU thread, with up to 7 runs at once.
- **The integration timings ran while the 6,000-epoch run was still using one core.**
- **Two refinement timings differ:** about 1.7 s in the main runs, which also record energies at every step, versus 0.39 s in the fairness check, which doesn't.

### Math left open

- Why nearest-sign targets are harder for an ordinary network (the sign-jump explanation is a guess).
- How fast the noisy dynamics mix.
- How much each valid answer is weighted at small temperature.
- Learning theory for finite networks.

### Implementation notes

- **Some scripts changed between runs.** `train_research.py`, `projection.py` and the default model in the analysis scripts were edited during the campaign: only the group list and the model choice, after selection. So the source fingerprints in `metadata.json` differ between runs. Each run's `config.json` lists its full settings.
- **`checkpoint_last.pt` holds the last epoch; `checkpoint_best.pt` holds the best validation epoch.** A full checkpoint is also saved every 1,000 epochs.

## H. Reproducing

Use Python 3.12 with `pip install -r requirements.txt`, plus `matplotlib` for the plots. Run each command from the repository root:

```bash
export CAMPAIGN=20261203_223307          # or leave unset to use the newest campaign
python experiments/target_study.py       # path lengths (no training)
python experiments/train_research.py reference targets --seeds 0 1 2
python experiments/train_research.py expressivity_fixed --seeds 0 1 2
python experiments/train_research.py expressivity_nearest --seeds 0
python experiments/train_research.py new_split --seeds 0 1 2
python experiments/train_research.py longer --seeds 0
python experiments/projection.py         # P1-P6, graph-level data
python experiments/bound_check.py        # Question 1 bound
python experiments/stochastic.py         # Question 2 (S1-S6, temperature sweep, mixing)
python -c "import sys; sys.path.insert(0, 'experiments'); import stochastic; stochastic.fairness_check()"
python experiments/distribution.py       # spread of answers (needs stochastic.py first)
python experiments/integration.py        # Question 3
python experiments/aggregate.py          # summary.csv, tables.json, plots/
```

To start a new campaign, run:

```bash
python -c "import sys; sys.path.insert(0, 'experiments'); import campaign; print(campaign.new_campaign().name)"
```

How skipping and resuming work:

- **Finished runs are skipped.** Rerunning a command only does the missing work.
- **Interrupted training resumes.** If a training process is killed, its status changes to `interrupted` the next time any command reads it. Running the same `train_research.py` command again then continues from `checkpoint_last.pt`, at most 100 epochs back. The test `test_interrupted_training_resumes_exactly` checks that the resumed run is identical to an uninterrupted one.
- **The aggregate script writes only inside the current campaign.**
