"""Energies on SO(n) whose minimizers are valid signed permutations, and refinement."""

import torch

from features import matching_residual
from geometry import random_skew, skew
from integrators import exponential_step


def energies(Q, A, B):
    """Graph energy ||B - M A M^T||^2 / n^2 and permutation energy, each [batch]."""
    n = Q.shape[-1]
    graph = matching_residual(Q, A, B).square().sum(dim=(-2, -1)) / n**2
    perm = 1 - Q.pow(4).sum(dim=(-2, -1)) / n
    return graph, perm


def projected_gradient(Q, A, B, beta):
    """skew(Q^T grad E): the Riemannian gradient in the body frame, [batch, n, n]."""
    with torch.enable_grad():  # works even when the caller disabled gradients
        Q = Q.detach().requires_grad_(True)
        graph, perm = energies(Q, A, B)
        gradient, = torch.autograd.grad((graph + beta * perm).sum(), Q)
    return skew(Q.detach().transpose(-1, -2) @ gradient)


def temperature_schedule(name, temperature, steps):
    """One temperature per step: "fixed", or "anneal" from T down to T/100."""
    if name == "fixed":
        return [temperature] * steps
    return [temperature * 0.01 ** (k / max(steps - 1, 1)) for k in range(steps)]


def refine(Q, A, B, config, generator=None, record=None, *, step=exponential_step):
    """Deterministic (temperature 0) or Langevin refinement on SO(n).

    The default uses Q <- Q exp(-h G + sqrt(2 T h) Z).
    For deterministic refinement, step can be another SO(n) update.
    record(k, Q) is called before each step and once at the end.
    """
    A, B = A.to(Q.dtype), B.to(Q.dtype)
    h, steps = config["refine_step_size"], config["refine_steps"]
    schedule = temperature_schedule(config.get("schedule", "fixed"),
                                    config.get("temperature", 0.0), steps)
    for k, T in enumerate(schedule):
        if record is not None:
            record(k, Q)
        velocity = -projected_gradient(Q, A, B, config["beta"])
        if T > 0:
            noise = (2 * T * h) ** 0.5 * random_skew(len(Q), Q.shape[-1], generator).to(Q)
            Q = exponential_step(Q, h * velocity + noise, 1)
        else:
            Q = step(Q, velocity, h)
    if record is not None:
        record(steps, Q)
    return Q
