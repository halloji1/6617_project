import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

from itertools import product

import pytest

import data
import geometry
from energy import energies, projected_gradient, refine
from features import compatibility_mask, structural_cost
from geometry import commutator, sample_so, skew
from integrators import cayley_step, euler_step, exponential_step, givens_step
from models import DoubleBracketFM, make_spectrum
from pipeline import fit, make_eval_set

N = 5


def batch_of(n=N, size=24):
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(1)
    return data.stack([data.make_graph_pair(n, 0.5, generator) for _ in range(size)])


def test_refinement_cayley_preserves_so():
    batch = batch_of()
    Q0 = sample_so(N, len(batch["A"]))
    config = {"refine_steps": 20, "refine_step_size": 1.0, "beta": 0.1}
    Q = refine(Q0, batch["A"], batch["B"], config, step=cayley_step)
    identity = torch.eye(N, dtype=Q.dtype).expand_as(Q)
    torch.testing.assert_close(Q.mT @ Q, identity, atol=1e-12, rtol=0)
    torch.testing.assert_close(torch.linalg.det(Q), torch.ones_like(Q[:, 0, 0]),
                               atol=1e-12, rtol=0)
    initial = sum(w * result for w, result in zip((1.0, 0.1), energies(Q0, batch["A"].double(),
                                                                    batch["B"].double())))
    graph, perm = energies(Q, batch["A"].double(), batch["B"].double())
    assert (graph + 0.1 * perm < initial).all()


# --- targets ---------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["fixed", "random_sign", "nearest_sign"])
def test_targets(strategy):
    P = batch_of()["P"]
    signed = geometry.to_signed_permutation(P)
    before = signed.clone()
    Q0, omega = geometry.sample_start_and_generator(signed, target_strategy=strategy)
    assert torch.equal(signed, before)  # the input is not modified
    target = Q0 @ torch.matrix_exp(omega)
    assert torch.allclose(target.abs(), P.double(), atol=1e-8)
    assert torch.allclose(torch.linalg.det(target), torch.ones(len(P)).double())


def test_nearest_sign_is_optimal():
    P = batch_of()["P"].double()
    Q0 = sample_so(N, len(P))
    target = geometry.nearest_signed_target(Q0, P)
    best = torch.full((len(P),), float("inf")).double()
    for signs in product([-1.0, 1.0], repeat=N):
        candidate = P * torch.tensor(signs).double()
        distance = torch.linalg.matrix_norm(Q0 - candidate)
        distance[torch.linalg.det(candidate) < 0] = float("inf")
        best = torch.minimum(best, distance)
    assert torch.allclose(torch.linalg.matrix_norm(Q0 - target), best)


def test_nearest_sign_paths_follow_sign_changes():
    # Q0 -> Q0 D turns the target generator into D Omega D.
    P = batch_of()["P"].double()
    Q0 = sample_so(N, len(P))
    D = torch.diag(torch.tensor([-1.0, 1, -1, 1, 1])).double()

    def omega(Q):
        target = geometry.nearest_signed_target(Q, P)
        return geometry.skew_matrix_log(Q.transpose(1, 2) @ target)

    assert torch.allclose(omega(Q0 @ D), D @ omega(Q0) @ D, atol=1e-8)


def test_random_signs_are_uniform():
    P = torch.eye(3)[None].repeat(8000, 1, 1)
    D = torch.diagonal(geometry.random_signed_target(P), dim1=1, dim2=2)
    _, counts = torch.unique(D, dim=0, return_counts=True)
    assert len(counts) == 4 and (counts - 2000).abs().max() < 200


# --- graph-aware recovery --------------------------------------------------

def test_mask_keeps_every_isomorphism():
    perms = data.all_permutations(N)
    matrices = torch.eye(N)[torch.from_numpy(perms)]
    batch = batch_of()
    mask = compatibility_mask(batch["A"], batch["B"])
    for A, B, m in zip(batch["A"], batch["B"], mask):
        valid = ((matrices @ A @ matrices.transpose(1, 2)) == B).all(dim=(1, 2))
        assert valid.any() and (matrices[valid].bool() <= m).all()


def test_mask_agrees_with_the_cost():
    batch = batch_of()
    cost = structural_cost(batch["A"], batch["B"], torch.tensor([1.3, 2.7, 5.1]))
    assert torch.equal(cost <= 1e-9, compatibility_mask(batch["A"], batch["B"]))


def test_compatible_projection():
    batch = batch_of()
    mask = compatibility_mask(batch["A"], batch["B"])
    P = geometry.compatible_projection(torch.rand(len(mask), N, N), mask)
    assert (P.sum(1) == 1).all() and (P.sum(2) == 1).all() and (P.bool() <= mask).all()
    with pytest.raises(ValueError):
        geometry.compatible_projection(torch.rand(1, 3, 3), torch.zeros(1, 3, 3).bool())


def test_soft_projection_limits():
    batch = batch_of()
    Q = sample_so(N, 24)
    cost = structural_cost(batch["A"], batch["B"], torch.ones(3))
    assert torch.equal(geometry.graph_aware_projection(Q, cost, 0.0),
                       geometry.project_to_permutation(Q))
    P = geometry.graph_aware_projection(Q, cost, 1e6)
    assert ((P * cost).sum() == 0)


# --- expressivity ----------------------------------------------------------

def test_bracket_formulas():
    n = 6
    S = geometry.sym(torch.randn(n, n).double())
    for name in ("unit", "repeated"):
        lam = make_spectrum(n, name).double()
        Lambda = torch.diag(lam)
        bracket = commutator(S, Lambda)
        assert torch.allclose(bracket, (lam[None, :] - lam[:, None]) * S)
        # Orbit tangent in the body frame: [[S, L], L]_ij = (l_i - l_j)^2 S_ij.
        assert torch.allclose(commutator(bracket, Lambda), (lam[:, None] - lam[None]) ** 2 * S)
        rank = torch.linalg.matrix_rank(torch.stack([
            commutator(geometry.sym(e.view(n, n)), Lambda).flatten()
            for e in torch.eye(n * n).double()]))
        assert rank == {"unit": 15, "repeated": 9}[name]


def test_repeated_spectrum_blocks_same_group_entries():
    batch = batch_of(6)
    model = DoubleBracketFM(6, model_type="double_bracket", spectrum="repeated")
    omega = model(sample_so(6, 24).float(), batch["A"], batch["B"], torch.rand(24, 1))
    lam = make_spectrum(6, "repeated")
    assert (omega[:, lam[:, None] == lam[None, :]].abs() < 1e-6).all()


# --- energy and stochastic refinement --------------------------------------

def test_energy_zero_exactly_at_valid_signed_permutations():
    batch = batch_of()
    target = geometry.random_signed_target(batch["P"])
    graph, perm = energies(target, batch["A"].double(), batch["B"].double())
    assert (graph == 0).all() and (perm == 0).all()
    graph, perm = energies(sample_so(N, 24), batch["A"].double(), batch["B"].double())
    assert (perm > 0).all() and (graph >= 0).all()


def test_projected_gradient_matches_finite_differences():
    batch = batch_of()
    A, B, Q = batch["A"].double(), batch["B"].double(), sample_so(N, 24)
    with torch.no_grad():  # must still work for frozen models
        G = projected_gradient(Q, A, B, beta=0.3)
    assert torch.equal(G, -G.transpose(1, 2))
    Z = geometry.random_skew(24, N)

    def energy(h):
        graph, perm = energies(Q @ torch.matrix_exp(h * Z), A, B)
        return graph + 0.3 * perm

    numeric = (energy(1e-5) - energy(-1e-5)) / 2e-5
    assert torch.allclose((G * Z).sum(dim=(1, 2)), numeric, atol=1e-8)


def test_random_skew_is_orthonormal_gaussian():
    Z = geometry.random_skew(20000, 4, torch.Generator().manual_seed(0))
    coordinates = Z[:, *torch.triu_indices(4, 4, 1)] * 2**0.5
    covariance = coordinates.T @ coordinates / len(Z)
    assert torch.allclose(covariance, torch.eye(6).double(), atol=0.05)


def test_refinement_stays_on_so_and_descends():
    batch = batch_of()
    A, B, Q = batch["A"].double(), batch["B"].double(), sample_so(N, 24)
    config = {"refine_step_size": 0.2, "refine_steps": 100, "beta": 0.1}
    total = lambda X: sum(w * e for w, e in zip((1, 0.1), energies(X, A, B)))
    assert (total(refine(Q, A, B, config)) < total(Q)).all()
    noisy = refine(Q, A, B, {**config, "temperature": 0.01})
    assert torch.allclose(noisy.transpose(1, 2) @ noisy, torch.eye(N).double(), atol=1e-10)
    assert torch.allclose(torch.linalg.det(noisy), torch.ones(24).double())


def test_langevin_matches_the_gibbs_average():
    # Compare the mean energy with importance sampling from Haar on SO(3).
    A = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0.0]]).double()[None]
    T, beta, chains = 0.1, 0.5, 4000  # colder chains mix too slowly for a test
    total = lambda X: energies(X, A, A)[0] + beta * energies(X, A, A)[1]
    torch.manual_seed(0)
    haar = total(sample_so(3, 200000))
    weights = torch.softmax(-haar / T, dim=0)
    exact = (weights * haar).sum()
    Q = refine(sample_so(3, chains), A, A, {"refine_step_size": 0.05, "refine_steps": 1000,
                                            "beta": beta, "temperature": T},
               torch.Generator().manual_seed(0))
    assert (total(Q).mean() - exact).abs() < 0.05 * exact + 0.002


# --- integrators -----------------------------------------------------------

def test_orthogonality_of_integrators():
    Q, omega = sample_so(N, 8), 2 * geometry.random_skew(8, N)
    defect = lambda X: torch.linalg.matrix_norm(
        X.transpose(1, 2) @ X - torch.eye(N).double()).max()
    for step in (exponential_step, cayley_step, givens_step,
                 lambda *a: givens_step(*a, keep=3)):
        assert defect(step(Q, omega, 0.3)) < 1e-12
    assert defect(euler_step(Q, omega, 0.3)) > 1e-2


def test_local_errors():
    Q, omega = sample_so(N, 8), geometry.random_skew(8, N)
    error = lambda step, h: torch.linalg.matrix_norm(
        step(Q, omega, h) - exponential_step(Q, omega, h)).mean()
    for step, order in ((cayley_step, 3), (euler_step, 2), (givens_step, 2)):
        ratio = error(step, 0.02) / error(step, 0.01)
        assert abs(ratio.log2() - order) < 0.1


def test_single_givens_rotation_is_exact():
    Q = sample_so(N, 2)
    omega = torch.zeros(2, N, N).double()
    omega[:, 1, 3], omega[:, 3, 1] = 0.7, -0.7
    assert torch.allclose(givens_step(Q, omega, 1.0), exponential_step(Q, omega, 1.0))
    assert torch.allclose(givens_step(Q, omega, 1.0, keep=1), exponential_step(Q, omega, 1.0))


# --- resuming --------------------------------------------------------------

def test_interrupted_training_resumes_exactly(tmp_path):
    batch = batch_of(4, 16)
    samples = [dict(zip("ABP", values)) for values in zip(*batch.values())]
    val = make_eval_set(samples, 0)
    config = {"learning_rate": 1e-3, "batch_size": 8, "epochs": 120, "val_every": 20,
              "device": "cpu", "target_strategy": "nearest_sign"}

    def train(directory, epochs, seed=3):
        torch.manual_seed(seed)
        model = DoubleBracketFM(4, 8)
        return fit(model, samples, {**config, "epochs": epochs}, val, directory), model

    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    full, model_a = train(tmp_path / "a", 120)
    train(tmp_path / "b", 100)
    resumed, model_b = train(tmp_path / "b", 120, seed=99)  # the seed must not matter
    assert full == resumed
    for a, b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(a, b)
