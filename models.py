"""Neural networks that predict the generator Omega(Q, A, B, t)."""

import torch
from torch import nn

from features import matching_residual, structural_cost
from geometry import commutator, skew, sym


def make_mlp(input_dim, hidden_dim, output_dim, hidden_layers=2):
    layers = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
    for _ in range(hidden_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
    return nn.Sequential(*layers, nn.Linear(hidden_dim, output_dim))


def make_spectrum(n, name):
    if name == "repeated":
        return (torch.arange(n) >= n // 2).float()
    return torch.linspace(0, {"unit": 1, "integer": n - 1}[name], n)


class DoubleBracketFM(nn.Module):
    """Model A: Omega = [Q^T N Q, Lambda] + R, with N symmetric and R skew.

    The default arguments give the original Model A. The options are:
    model_type       "hybrid" (both terms), "double_bracket" (only the bracket),
                     or "direct" (only R)
    conditioning     "raw" (A, B), "structural" (adds C), or
                     "structural_and_residual" (adds C and D(Q))
    feature_scale    feature standard deviations, [3], used to compute C
    symmetric_state  "X" (original) or "Q": the state given to the symmetric head
    spectrum         "unit" (0, ..., 1), "integer" (0, ..., n - 1), or "repeated"
                     (half 0, half 1)
    """

    def __init__(self, n, hidden_dim=64, hidden_layers=2, model_type="hybrid",
                 conditioning="raw", feature_scale=None, symmetric_state="X",
                 spectrum="unit"):
        super().__init__()
        self.n = n
        self.model_type = model_type
        self.conditioning = conditioning
        self.symmetric_state = symmetric_state
        scale = torch.ones(3) if feature_scale is None else feature_scale
        self.register_buffer("feature_scale", scale)
        self.register_buffer("Lambda", torch.diag(make_spectrum(n, spectrum)))

        num_matrices = {"raw": 3, "structural": 4, "structural_and_residual": 5}[conditioning]
        input_dim = num_matrices * n * n + 1  # flattened matrices and t
        mlp_args = (input_dim, hidden_dim, n * n, hidden_layers)
        if model_type in ("hybrid", "double_bracket"):
            self.symmetric_head = make_mlp(*mlp_args)
        if model_type in ("hybrid", "direct"):
            self.residual_head = make_mlp(*mlp_args)

    def forward(self, Q, A, B, t):
        # Q, A, B: [batch, n, n]; t: [batch, 1]
        condition = [A.flatten(1), B.flatten(1)]
        if self.conditioning != "raw":
            condition.append(structural_cost(A, B, self.feature_scale).flatten(1))
        if self.conditioning == "structural_and_residual":
            # D depends on Q only through Q * Q, so it ignores the signs of Q.
            condition.append(matching_residual(Q, A, B).flatten(1))
        condition = torch.cat(condition + [t], dim=1)

        omega = 0
        if self.model_type != "direct":
            omega = omega + self.bracket_term(Q, condition)
        if self.model_type != "double_bracket":
            K = self.residual_head(torch.cat([Q.flatten(1), condition], dim=1))
            omega = omega + skew(K.view(-1, self.n, self.n))  # R
        return omega

    def bracket_term(self, Q, condition):
        Qt = Q.transpose(-1, -2)
        state = Q @ self.Lambda @ Qt if self.symmetric_state == "X" else Q
        H = self.symmetric_head(torch.cat([state.flatten(1), condition], dim=1))
        N = sym(H.view(-1, self.n, self.n))
        # Q^T N Q is symmetric in exact arithmetic; sym removes rounding error.
        S = sym(Qt @ N @ Q)
        return commutator(S, self.Lambda)  # symmetric-diagonal commutator is skew


def build_model(config, feature_scale=None):
    keys = ("hidden_layers", "model_type", "conditioning", "symmetric_state", "spectrum")
    options = {key: config[key] for key in keys if key in config}
    return DoubleBracketFM(config["n"], config["hidden_dim"],
                           feature_scale=feature_scale, **options)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def matched_hidden_dim(config):
    """Width giving this model about as many parameters as a hybrid of config's width."""
    target = count_parameters(build_model({**config, "model_type": "hybrid"}))
    widths = range(config["hidden_dim"], 3 * config["hidden_dim"])
    return min(widths, key=lambda w: abs(
        count_parameters(build_model({**config, "hidden_dim": w})) - target))
