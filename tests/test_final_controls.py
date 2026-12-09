import sys
from itertools import product
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

from energy import energies
from evaluation import valid_permutations
from features import compatibility_mask
from final_controls import masked_exact, polar_start
from geometry import sample_so, to_signed_permutation
from metrics import valid_solution_rate
from stochastic import nearest_valid_distance


def path_graph(n):
    A = torch.zeros((n, n), dtype=torch.float64)
    i = torch.arange(n - 1)
    A[i, i + 1] = A[i + 1, i] = 1
    return A


def test_classical_initializers_and_exact_search():
    A = path_graph(6)[None]
    P = torch.eye(6, dtype=A.dtype)[[5, 0, 3, 1, 4, 2]][None]
    B = P @ A @ P.mT
    actual, checked = masked_exact(A, B, compatibility_mask(A, B))
    assert valid_solution_rate(A, B, actual) == 1.0
    assert checked[0] > 0

    # Identical feature columns can make the score rank deficient.
    C = torch.ones_like(A)
    Q = polar_start(C, 1.0)
    torch.testing.assert_close(Q.mT @ Q, torch.eye(6, dtype=Q.dtype)[None])
    torch.testing.assert_close(torch.linalg.det(Q), torch.ones(1, dtype=Q.dtype))


def test_valid_distance_enforces_orientation():
    n = 4
    A = path_graph(n)
    B = A[[2, 3, 1, 0]][:, [2, 3, 1, 0]]
    Q = sample_so(n, 12, torch.Generator().manual_seed(19))
    signs = torch.tensor(list(product((-1, 1), repeat=n)), dtype=torch.float64)
    P = valid_permutations(A, B)
    lifts = (P[:, None] * signs[None, :, None, :]).flatten(0, 1)
    same_orientation = lifts[torch.linalg.det(lifts) > 0]
    distance = torch.linalg.matrix_norm(Q[:, None] - same_orientation).min(dim=1).values
    unrestricted = torch.linalg.matrix_norm(Q[:, None] - lifts).min(dim=1).values
    assert (distance > unrestricted + 1e-9).any()
    actual = nearest_valid_distance(Q, {"A": A.expand_as(Q), "B": B.expand_as(Q)})
    torch.testing.assert_close(actual, distance)


def test_energy_invariant_under_signed_graph_automorphism():
    A = path_graph(6)
    reverse = torch.eye(6, dtype=A.dtype).flip(0)
    W = to_signed_permutation(reverse)
    P = torch.eye(6, dtype=A.dtype)[[5, 0, 3, 1, 4, 2]]
    B = P @ A @ P.mT
    Q = sample_so(6, 8, torch.Generator().manual_seed(18))
    before = energies(Q, A, B)
    after = energies(Q @ W, A, B)
    for original, transformed in zip(before, after):
        torch.testing.assert_close(original, transformed, atol=1e-14, rtol=0)
