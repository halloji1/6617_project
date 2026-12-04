"""Evaluation metrics. Inputs are batched matrices [batch, n, n]."""

import torch


def orthogonality_error(Q):
    """||Q^T Q - I||_F per sample: [batch]."""
    identity = torch.eye(Q.shape[-1], dtype=Q.dtype, device=Q.device)
    return torch.linalg.matrix_norm(Q.transpose(-1, -2) @ Q - identity)


def exact_match_accuracy(P_pred, P_true):
    """Fraction of predictions equal to the recorded permutation."""
    return (P_pred == P_true).all(dim=(-2, -1)).double().mean().item()


def node_matching_accuracy(P_pred, P_true):
    """Fraction of vertices mapped as in the recorded permutation."""
    return (P_pred.argmax(dim=-1) == P_true.argmax(dim=-1)).double().mean().item()


def graph_matching_error(A, B, P_pred):
    """||B - P A P^T||_F^2 per sample: [batch]."""
    residual = B - P_pred @ A @ P_pred.transpose(-1, -2)
    return residual.square().sum(dim=(-2, -1))


def valid_solution_rate(A, B, P_pred):
    """Fraction with B = P A P^T. Exact comparison is safe: all entries are 0 or 1."""
    return (graph_matching_error(A, B, P_pred) == 0).double().mean().item()


def signed_permutation_distance(Q, P_pred):
    """||Q - S||_F to the nearest signed permutation S, per sample: [batch].

    P_pred must be the Hungarian projection of Q; then S = P_pred * sign(Q).
    """
    S = P_pred.to(Q.dtype) * torch.sign(Q)
    return torch.linalg.matrix_norm(Q - S)


def endpoint_error(Q, P_signed):
    """||Q - P_signed||_F per sample: [batch]."""
    return torch.linalg.matrix_norm(Q - P_signed)


def per_sample(Q, P_pred, A, B, P_true):
    """Every metric for each sample, as a dictionary of [batch] tensors."""
    P_pred, P_true = P_pred.double(), P_true.double()
    error = graph_matching_error(A.double(), B.double(), P_pred)
    correct = P_pred.argmax(dim=-1) == P_true.argmax(dim=-1)
    nearest = (P_pred * Q.abs()).sum(dim=(-2, -1))
    return {
        "valid_solution": (error == 0).int(),
        "exact_match": correct.all(dim=-1).int(),
        "node_matching_accuracy": correct.double().mean(dim=-1),
        "graph_matching_error": error,
        # Uses the assignment with the largest sum |Q|, so it does not depend on
        # how P_pred was chosen when P_pred is the plain Hungarian projection.
        "signed_permutation_distance":
            (Q.square().sum(dim=(-2, -1)) + Q.shape[-1] - 2 * nearest).clamp(min=0).sqrt(),
        "orthogonality_error": orthogonality_error(Q),
    }
