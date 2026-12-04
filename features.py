"""Graph matching features. Rows index nodes of B; columns index nodes of A."""

import torch


def node_features(A):
    """F(A) = [d, A d, A^2 d]: [batch, n, 3], with d the node degrees."""
    d = A.sum(dim=-1, keepdim=True)
    return torch.cat([d, A @ d, A @ A @ d], dim=-1)


def fit_feature_scale(A):
    """Standard deviation of each feature over all nodes of the training graphs: [3]."""
    return node_features(A).flatten(0, 1).std(dim=0)


def structural_cost(A, B, scale):
    """C_ij = ||F(B)_i - F(A)_j||^2, with features divided by scale: [batch, n, n]."""
    FA, FB = node_features(A) / scale, node_features(B) / scale
    return (FB[:, :, None] - FA[:, None, :]).square().sum(dim=-1)


def matching_residual(Q, A, B):
    """D = B - M A M^T with M = Q * Q (doubly stochastic): [batch, n, n]."""
    M = Q.square()
    return B - M @ A @ M.transpose(-1, -2)


def compatibility_mask(A, B):
    """Boolean [batch, n, n]: do node i of B and node j of A have equal features?

    The features are integers, so the comparison is exact (tolerance 0).
    """
    return (node_features(B)[:, :, None] == node_features(A)[:, None, :]).all(dim=-1)
