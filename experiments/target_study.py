"""Training-free comparison of target sign choices (phase III, section 6.4)."""

from itertools import product

import numpy as np
import torch

import campaign as cp
from geometry import nearest_signed_target, random_signed_target, sample_so, skew_matrix_log, \
    to_signed_permutation, _try_skew_log

COUNT = 20000


def measure(n, strategy, P, Q0):
    generator = torch.Generator().manual_seed(1)
    target = {"fixed": lambda: to_signed_permutation(P),
              "random_sign": lambda: random_signed_target(P, generator),
              "nearest_sign": lambda: nearest_signed_target(Q0, P)}[strategy]()
    relative = Q0.transpose(1, 2) @ target
    omega, valid = _try_skew_log(relative, 1e-8)
    norm = torch.linalg.matrix_norm(omega)[valid]
    error = torch.linalg.matrix_norm(torch.matrix_exp(omega) - relative)[valid]
    chord = torch.linalg.matrix_norm(Q0 - target)
    angle = torch.linalg.eigvals(relative).angle().abs().amax(dim=1)
    return {"n": n, "strategy": strategy, "samples": len(P),
            "chordal_mean": chord.mean().item(), "chordal_std": chord.std().item(),
            "generator_norm_mean": norm.mean().item(), "generator_norm_std": norm.std().item(),
            "generator_norm_quantiles_5_50_95":
                [norm.quantile(q).item() for q in (0.05, 0.5, 0.95)],
            "zero_loss": (norm**2).mean().item() / n**2,
            "max_angle_above_0.9pi": (angle > 0.9 * np.pi).double().mean().item(),
            "reconstruction_max": error.max().item(),
            "rejection_rate": 1 - valid.double().mean().item()}, norm.numpy()


def chordal_versus_geodesic(n, count=1000):
    """Is the chordally nearest sign choice also the geodesically nearest one?"""
    torch.manual_seed(5)
    P = torch.stack([torch.eye(n)[torch.randperm(n)] for _ in range(count)]).double()
    Q0 = sample_so(n, count)
    norms = []
    for signs in product([-1.0, 1.0], repeat=n):
        target = P * torch.tensor(signs).double()
        omega, valid = _try_skew_log(Q0.transpose(1, 2) @ target, 1e-8)
        size = torch.linalg.matrix_norm(omega)
        size[(torch.linalg.det(target) < 0) | ~valid] = float("inf")
        norms.append(size)
    best = torch.stack(norms).amin(dim=0)
    chosen = torch.linalg.matrix_norm(
        skew_matrix_log(Q0.transpose(1, 2) @ nearest_signed_target(Q0, P)))
    return {"n": n, "samples": count,
            "same_choice": (chosen - best < 1e-9).double().mean().item(),
            "mean_chordal_nearest_norm": chosen.mean().item(),
            "mean_geodesic_nearest_norm": best.mean().item()}


def main():
    campaign = cp.current_campaign()
    config = {"seed": 0, "count": COUNT, "n": [4, 6, 8]}
    if cp.completed(campaign, "signed_targets", "path_lengths", 0):
        return
    with cp.run(campaign, "signed_targets", "path_lengths", 0, config) as path:
        rows, arrays = [], {}
        for n in config["n"]:
            torch.manual_seed(0)
            P = torch.stack([torch.eye(n)[torch.randperm(n)] for _ in range(COUNT)]).double()
            Q0 = sample_so(n, COUNT)
            for strategy in ("fixed", "random_sign", "nearest_sign"):
                row, arrays[f"n{n}_{strategy}"] = measure(n, strategy, P, Q0)
                rows.append(row)
                print(row)
        result = {"strategies": rows, "chordal_vs_geodesic": [chordal_versus_geodesic(n) for n in (4, 6)]}
        print(result["chordal_vs_geodesic"])
        cp.write_json(path / "metrics.json", result)
        cp.write_csv(path / "strategies.csv", rows)
        np.savez_compressed(path / "generator_norms.npz", **arrays)


if __name__ == "__main__":
    main()
