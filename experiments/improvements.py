"""E3-E5 and follow-ups. Each change is measured against n6_hybrid_structural_and_residual."""

import torch

from common import LONG, evaluate, matched, run_all
from data import all_permutations, canonical_code_and_automorphisms, stack
from geometry import sample_so
from metrics import graph_matching_error
from pipeline import sample

FULL = "structural_and_residual"
BASELINE = {**LONG, "conditioning": FULL}
WIDE = {**BASELINE, "hidden_dim": 256}


def configs():
    final = {**WIDE, "symmetric_state": "Q", "epochs": 3000}
    n4 = {**BASELINE, "n": 4, "split": "pair", "num_train": 1024, "num_val": 256, "num_test": 256}
    return {
        "n6_hybrid_structural": {**BASELINE, "conditioning": "structural"},        # E3
        "n6_fixed_labels": {**BASELINE, "relabel": False},
        "n6_graph_loss": {**BASELINE, "loss_type": "combined", "alpha": 0.5, "beta": 0.0},  # E5
        "n6_both_losses": {**BASELINE, "loss_type": "combined", "alpha": 0.5, "beta": 0.1},
        "n6_integer_spectrum": {**BASELINE, "spectrum": "integer"},
        "n6_Q_state": {**BASELINE, "symmetric_state": "Q"},
        "n6_wide": WIDE,
        "n6_wide_raw": {**WIDE, "conditioning": "raw"},
        "n6_wide_direct": matched({**WIDE, "model_type": "direct"}),
        "n6_final": final,
        "n6_final_raw": {**final, "conditioning": "raw"},
        "n6_final_original_X": {**final, "symmetric_state": "X"},
        "n4_hybrid": n4,
        "n4_hybrid_raw": {**n4, "conditioning": "raw"},
    }


def condition_test(model, data, config):
    """The same test as D4."""
    test = data["test"]
    A, B = test["A"], test["B"]
    order = torch.randperm(len(A), generator=torch.Generator().manual_seed(0))
    conditions = {"correct": None, "shuffled": (A[order], B[order]),
                  "zero": (torch.zeros_like(A), torch.zeros_like(B))}
    return {name: evaluate(model, test, config, c) for name, c in conditions.items()}


def coverage(model, data, config, num_graphs=32, num_draws=64):
    """How many of a graph pair's valid solutions appear among repeated samples?"""
    perms = all_permutations(config["n"])
    chosen = []
    for s in data["test_samples"]:
        count = canonical_code_and_automorphisms(s["A"], perms)[1]
        if 2 <= count <= 12 and len(chosen) < num_graphs:
            chosen.append((s, count))
    generator = torch.Generator().manual_seed(7)
    rows = []
    for s, count in chosen:
        batch = stack([s] * num_draws)
        Q0 = sample_so(config["n"], num_draws, generator)
        _, P = sample(model, batch["A"], batch["B"], config, Q0=Q0)
        is_valid = graph_matching_error(batch["A"], batch["B"], P) == 0
        distinct = len({tuple(p.flatten().tolist()) for p in P[is_valid]})
        rows.append({"solutions": count, "distinct_found": distinct,
                     "coverage": distinct / count, "valid_rate": is_valid.float().mean().item()})
    return rows


def final_analysis(model, data, config):
    return {
        "conditions": condition_test(model, data, config),
        "coverage": coverage(model, data, config),
        "integration": {k: evaluate(model, data["test"], {**config, "integration_steps": k})
                        for k in (10, 20, 50, 100)},
    }


if __name__ == "__main__":
    chosen = configs()
    run_all(chosen, {name: final_analysis for name in chosen if name.startswith("n6_final")})
