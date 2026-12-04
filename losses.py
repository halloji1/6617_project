"""Training objectives."""

import torch

from features import matching_residual


def flow_matching(omega_pred, omega):
    return (omega_pred - omega).square().mean()


def endpoint_losses(omega_pred, Qt, t, A, B):
    """Graph and permutation losses at the extrapolated endpoint.

    Q_end = Q_t exp((1 - t) Omega) is exact on a conditional path. For a learned
    field it only extrapolates; it is not the solution of the ODE.
    """
    Q_end = Qt @ torch.matrix_exp((1 - t)[:, :, None] * omega_pred)
    graph = matching_residual(Q_end, A, B).square().mean()
    perm = 1 - Q_end.pow(4).sum(dim=(-2, -1)).mean() / Q_end.shape[-1]
    return graph, perm


def compute_losses(omega_pred, path, config):
    """Dictionary of loss components; "total" is the one to minimize."""
    fm = flow_matching(omega_pred, path["omega"])
    if config.get("loss_type", "flow_matching") == "flow_matching":
        return {"total": fm, "flow_matching": fm}
    graph, perm = endpoint_losses(omega_pred, path["Qt"], path["t"], path["A"], path["B"])
    total = fm + config["alpha"] * graph + config["beta"] * perm
    return {"total": total, "flow_matching": fm, "graph": graph, "perm": perm}
