import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

from data import GraphPairDataset

N = 5


def stacked(seed=0):
    dataset = GraphPairDataset(20, N, 0.5, seed)
    return [torch.stack([s[key] for s in dataset]) for key in ("A", "B", "P")]


def test_adjacency_matrices():
    A, B, _ = stacked()
    for M in (A, B):
        assert torch.equal(M, M.transpose(1, 2))
        assert (torch.diagonal(M, dim1=1, dim2=2) == 0).all()
        assert ((M == 0) | (M == 1)).all()


def test_permutations_are_valid():
    _, _, P = stacked()
    assert ((P == 0) | (P == 1)).all()
    assert (P.sum(dim=1) == 1).all() and (P.sum(dim=2) == 1).all()


def test_graph_pairs_match():
    A, B, P = stacked()
    assert torch.equal(B, P @ A @ P.transpose(1, 2))


def test_seeds_control_the_data():
    assert all(torch.equal(x, y) for x, y in zip(stacked(0), stacked(0)))
    assert not torch.equal(stacked(0)[0], stacked(1)[0])
