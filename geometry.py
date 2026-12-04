"""Matrix operations on SO(n). Matrices may have leading batch dimensions."""

import numpy as np
import torch
from scipy.linalg import logm
from scipy.optimize import linear_sum_assignment


def sym(M):
    return 0.5 * (M + M.transpose(-1, -2))


def skew(M):
    return 0.5 * (M - M.transpose(-1, -2))


def commutator(A, B):
    return A @ B - B @ A


def sample_so(n, batch_size, generator=None):
    """Uniform (Haar) samples from SO(n): [batch_size, n, n], float64, on CPU."""
    Q, R = torch.linalg.qr(
        torch.randn(batch_size, n, n, dtype=torch.float64, generator=generator)
    )
    # QR alone is not uniform; forcing diag(R) > 0 makes Q Haar on O(n).
    signs = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))  # [batch_size, n]
    Q = Q * signs[:, None, :]
    # Flip the first column when det(Q) = -1, so that det(Q) = +1.
    Q[:, :, 0] *= torch.linalg.det(Q).sign()[:, None]
    return Q


def to_signed_permutation(P):
    """P diag(det P, 1, ..., 1): flip the first column when det(P) = -1."""
    signed = P.to(torch.float64).clone()
    signed[..., :, 0] *= torch.linalg.det(signed).sign()[..., None]
    return signed


def admissible_signs(a, parity):
    """Best signs D in {-1, 1}^n for sum_i D_i a_i, given prod(D) = parity.

    a: [batch, n]; parity: [batch] with entries +1 or -1.
    """
    D = torch.where(a >= 0, 1.0, -1.0).to(a.dtype)
    wrong = D.prod(dim=-1) != parity
    # Flipping the sign with the smallest |a_i| loses the least.
    weakest = a.abs().argmin(dim=-1)
    rows = torch.nonzero(wrong).flatten()
    D[rows, weakest[rows]] *= -1
    return D


def nearest_signed_target(Q0, P):
    """P D in SO(n) that minimizes ||Q0 - P D||_F. All inputs [batch, n, n]."""
    P = P.to(Q0.dtype)
    a = (Q0 * P).sum(dim=-2)  # diagonal of Q0^T P: [batch, n]
    return P * admissible_signs(a, torch.linalg.det(P).round())[:, None, :]


def random_signed_target(P, generator=None):
    """P D in SO(n), with D uniform among the admissible sign choices."""
    P = P.to(torch.float64)
    D = 2.0 * torch.randint(0, 2, (len(P), P.shape[-1]), generator=generator).double() - 1
    # Flip the first sign where needed: this keeps D uniform.
    D[:, 0] *= D.prod(dim=-1) * torch.linalg.det(P).round()
    return P * D[:, None, :]


def _checked_log(L, Q, tol):
    """Skew part of a candidate log L of Q, and whether it is a valid log. Batched."""
    omega = skew(L.real)  # removes rounding error only; larger errors fail below
    norm = torch.linalg.matrix_norm
    imaginary = norm(L.imag) if L.is_complex() else torch.zeros(len(L))
    asymmetry = norm(L.real - omega)
    reconstruction = norm(torch.matrix_exp(omega) - Q)
    # "<=" is False for NaN, so NaN counts as invalid.
    return omega, (imaginary <= tol) & (asymmetry <= tol) & (reconstruction <= tol)


def _try_skew_log(Q, tol):
    """Logs of a batch [batch, n, n] and a [batch] mask of the valid ones."""
    # Q is normal, so Q = V diag(exp(i theta)) V^-1 and log Q = V diag(i theta) V^-1.
    eigenvalues, V = torch.linalg.eig(Q)
    L = V @ torch.diag_embed(1j * eigenvalues.angle()) @ torch.linalg.pinv(V)
    omega, valid = _checked_log(L, Q, tol)
    # Repeated eigenvalues can spoil V, so give SciPy a second try.
    for i in torch.nonzero(~valid).flatten().tolist():
        L = torch.from_numpy(np.asarray(logm(Q[i].numpy())))
        omega_i, valid_i = _checked_log(L[None], Q[i][None], tol)
        omega[i], valid[i] = omega_i[0], valid_i[0]
    return omega, valid


def skew_matrix_log(Q, tol=1e-8):
    """Real skew-symmetric logarithm of a rotation [n, n] or batch [..., n, n].

    Raises ValueError if the result is not a valid logarithm. This can happen
    when an eigenvalue of Q is at, or extremely close to, -1.
    """
    Q = Q.detach().to("cpu", torch.float64)
    omega, valid = _try_skew_log(Q.reshape(-1, *Q.shape[-2:]), tol)
    if not valid.all():
        raise ValueError(f"{int((~valid).sum())} matrices have no valid skew logarithm")
    return omega.reshape(Q.shape)


def sample_start_and_generator(P_signed, max_retries=10, generator=None, tol=1e-8,
                               target_strategy="fixed"):
    """Sample Q0 and compute Omega = log(Q0^T P_signed), both [batch, n, n].

    Starts without a valid logarithm are resampled, up to max_retries attempts.
    target_strategy: "fixed" uses P_signed as given; "random_sign" and
    "nearest_sign" choose other column signs. |target| = P in every case.
    """
    target = P_signed.detach().to("cpu", torch.float64).clone()
    if target_strategy == "random_sign":
        target = random_signed_target(target.abs(), generator)
    elif target_strategy not in ("fixed", "nearest_sign"):
        raise ValueError(f"Unknown target strategy: {target_strategy}")
    Q0, omega = torch.empty_like(target), torch.empty_like(target)
    todo = torch.arange(len(target))
    for _ in range(max_retries):
        Q0[todo] = sample_so(target.shape[-1], len(todo), generator)
        if target_strategy == "nearest_sign":
            target[todo] = nearest_signed_target(Q0[todo], target[todo].abs())
        relative = Q0[todo].transpose(-1, -2) @ target[todo]
        omega[todo], valid = _try_skew_log(relative, tol)
        todo = todo[~valid]
        if len(todo) == 0:
            return Q0, omega
    raise RuntimeError(f"No valid matrix logarithm after {max_retries} attempts")


def interpolate(Q0, omega, t):
    """Q_t = Q0 exp(t Omega). t is a number or has shape [batch, 1]."""
    t = torch.as_tensor(t, dtype=omega.dtype, device=omega.device).reshape(-1, 1, 1)
    return Q0 @ torch.matrix_exp(t * omega)


def project_to_permutation(Q):
    """Hungarian recovery: the permutation maximizing sum_ij P_ij |Q_ij|."""
    scores = Q.detach().abs().cpu()
    P = torch.zeros_like(scores)
    flat_scores = scores.reshape(-1, *Q.shape[-2:])
    flat_P = P.view(-1, *Q.shape[-2:])  # shares memory with P
    for b in range(len(flat_scores)):
        rows, cols = linear_sum_assignment(flat_scores[b].numpy(), maximize=True)
        flat_P[b, rows, cols] = 1
    return P.to(Q.device)


def graph_aware_projection(Q, C, gamma):
    """Soft recovery: the permutation maximizing sum_ij P_ij (|Q_ij| - gamma C_ij)."""
    score = Q.detach().abs().double().cpu() - gamma * C.detach().double().cpu()
    return torch.stack([_assign(s.numpy()) for s in score])


def compatible_projection(score, compatible):
    """Hard recovery: maximize sum_ij P_ij score_ij using only compatible entries.

    score: [batch, n, n]; compatible: boolean [batch, n, n]. A perfect compatible
    matching always exists for isomorphic graphs; otherwise ValueError is raised.
    """
    score = score.detach().double().cpu()
    compatible = compatible.cpu()
    # Any forbidden entry costs more than all allowed entries can ever gain.
    penalty = 1 + 2 * score.shape[-1] * score.abs().amax(dim=(-2, -1), keepdim=True)
    masked = torch.where(compatible, score, -penalty)
    P = torch.stack([_assign(s.numpy()) for s in masked])
    if not (P.bool() <= compatible).all():
        raise ValueError("No permutation satisfies the compatibility mask")
    return P


def _assign(score):
    rows, cols = linear_sum_assignment(score, maximize=True)
    P = torch.zeros(score.shape, dtype=torch.float64)
    P[rows, cols] = 1
    return P


def random_skew(batch_size, n, generator=None):
    """Standard Gaussian in so(n): sum over i<j of xi_ij (e_i e_j^T - e_j e_i^T) / sqrt(2).

    That basis is orthonormal for the Frobenius inner product.
    """
    xi = torch.randn(batch_size, n, n, dtype=torch.float64, generator=generator).triu(1)
    return (xi - xi.transpose(-1, -2)) / 2**0.5
