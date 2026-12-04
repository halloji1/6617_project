import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import pytest

import geometry
from integrators import exponential_step

N, BATCH = 5, 16
TOL = 1e-8


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def close(X, Y):
    return (X - Y).abs().max() < TOL


def assert_rotation(Q):
    assert close(Q.transpose(-1, -2) @ Q, torch.eye(N, dtype=Q.dtype))
    assert close(torch.linalg.det(Q), torch.ones(len(Q), dtype=Q.dtype))


def permutations():
    return torch.stack([torch.eye(N)[torch.randperm(N)] for _ in range(BATCH)])


def random_path():
    target = geometry.to_signed_permutation(permutations())
    Q0, omega = geometry.sample_start_and_generator(target)
    return Q0, omega, target


def test_sample_so():
    assert_rotation(geometry.sample_so(N, BATCH))


def test_signed_permutations():
    P = permutations()
    assert set(torch.linalg.det(P).round().tolist()) == {-1.0, 1.0}  # both cases occur
    signed = geometry.to_signed_permutation(P)
    assert_rotation(signed)
    assert torch.equal(signed.abs(), P.double())


def test_log_is_skew_and_reconstructs():
    Q0, omega, target = random_path()
    assert torch.equal(omega, -omega.transpose(1, 2))
    assert close(torch.matrix_exp(omega), Q0.transpose(1, 2) @ target)


def test_log_rejects_eigenvalue_minus_one():
    with pytest.raises(ValueError):
        geometry.skew_matrix_log(torch.diag(torch.tensor([-1.0, -1.0, 1.0])))


def test_log_agrees_with_scipy():
    for M in geometry.sample_so(N, BATCH):
        reference = torch.from_numpy(geometry.logm(M.numpy()).real.copy())
        assert close(geometry.skew_matrix_log(M), reference)


def test_log_handles_repeated_eigenvalues():
    c, s = torch.cos(torch.tensor(1.0)), torch.sin(torch.tensor(1.0))
    block = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    block = block / torch.linalg.det(block).sqrt()
    basis = geometry.sample_so(4, 1)[0]
    Q = basis @ torch.block_diag(block, block) @ basis.T
    for M in (Q, torch.eye(4)):
        assert close(torch.matrix_exp(geometry.skew_matrix_log(M)), M.double())


def test_bad_start_is_resampled(monkeypatch):
    bad = torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64))[None]
    good = geometry.sample_so(3, 1)
    starts = iter([bad, good])
    monkeypatch.setattr(geometry, "sample_so", lambda n, batch_size, generator=None: next(starts))
    Q0, _ = geometry.sample_start_and_generator(torch.eye(3)[None])
    assert torch.equal(Q0, good)


def test_resampling_is_bounded(monkeypatch):
    bad = torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64))[None]
    monkeypatch.setattr(geometry, "sample_so", lambda n, batch_size, generator=None: bad)
    with pytest.raises(RuntimeError):
        geometry.sample_start_and_generator(torch.eye(3)[None])


def test_interpolation():
    Q0, omega, target = random_path()
    assert close(geometry.interpolate(Q0, omega, 0.0), Q0)
    assert close(geometry.interpolate(Q0, omega, 1.0), target)
    assert_rotation(geometry.interpolate(Q0, omega, torch.rand(BATCH, 1)))


def test_exponential_integration():
    Q, omega, target = random_path()
    for _ in range(20):
        Q = exponential_step(Q, omega, 1 / 20)
        assert_rotation(Q)
    assert close(Q, target)  # exact for a constant generator


def test_hungarian_projection():
    P = permutations()
    signed = geometry.to_signed_permutation(P)
    assert torch.equal(geometry.project_to_permutation(signed), P.double())
