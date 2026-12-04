"""Single integration steps for dQ/dt = Q Omega. All have the form step(Q, omega, dt)."""

import torch


def exponential_step(Q, omega, dt):
    return Q @ torch.matrix_exp(dt * omega)


def euler_step(Q, omega, dt):
    """First order, and it leaves the orthogonal group."""
    return Q + dt * Q @ omega


def cayley_step(Q, omega, dt):
    """Q (I - h Omega/2)^-1 (I + h Omega/2), by solving a linear system."""
    identity = torch.eye(Q.shape[-1], dtype=Q.dtype, device=Q.device)
    half = 0.5 * dt * omega
    return Q @ torch.linalg.solve(identity - half, identity + half)


def givens_step(Q, omega, dt, keep=None):
    """Product over i<j of plane rotations with angles h omega_ij, in row order.

    keep: use only the largest |omega_ij| entries of each matrix (None: all).
    """
    batch, n = Q.shape[0], Q.shape[-1]
    rows, cols = torch.triu_indices(n, n, offset=1)
    angles = dt * omega[:, rows, cols]  # [batch, n(n-1)/2]
    order = torch.arange(len(rows)).expand(batch, -1)
    if keep is not None and keep < len(rows):
        order = angles.abs().topk(keep, dim=1).indices.sort(dim=1).values
    Q, each = Q.clone(), torch.arange(batch)
    for k in range(order.shape[1]):
        pair = order[:, k]
        i, j = rows[pair], cols[pair]
        c, s = torch.cos(angles[each, pair])[:, None], torch.sin(angles[each, pair])[:, None]
        Qi, Qj = Q[each, :, i], Q[each, :, j]
        # exp(theta (e_i e_j^T - e_j e_i^T)) acts on columns i and j only.
        Q[each, :, i], Q[each, :, j] = c * Qi - s * Qj, s * Qi + c * Qj
    return Q
