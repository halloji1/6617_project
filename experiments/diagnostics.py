"""D1-D4: is the original four-node pipeline correct, and can Model A learn?"""

import torch

from common import evaluate, fit, make_eval_set, save
from data import (
    GraphPairDataset,
    all_permutations,
    canonical_code_and_automorphisms,
    random_valid_rate,
    stack,
)
from geometry import interpolate, skew_matrix_log, to_signed_permutation
from metrics import valid_solution_rate
from models import DoubleBracketFM
from pipeline import held_out_loss, make_path, predict, train_one_epoch

N = 4
CONFIG = {"n": N, "hidden_dim": 64, "batch_size": 32, "learning_rate": 1e-3, "epochs": 200,
          "integration_steps": 20, "device": "cpu", "seed": 42}


class ZeroGenerator(torch.nn.Module):
    def forward(self, Q, A, B, t):
        return torch.zeros_like(Q)


class Oracle(torch.nn.Module):
    """Returns the true generator of each path. For debugging only: it uses P."""

    def __init__(self, omega):
        super().__init__()
        self.omega = omega

    def forward(self, Q, A, B, t):
        return self.omega


def train_original(samples):
    torch.manual_seed(CONFIG["seed"])
    model = DoubleBracketFM(N, CONFIG["hidden_dim"])
    return model, fit(model, samples, CONFIG)


def baselines(sets, samples, model):
    """D1. Every row uses the same graph pairs and the same starts."""
    result = {}
    for name in sets:
        random_rate = random_valid_rate(samples[name])
        learned = evaluate(model, sets[name], CONFIG)
        result[name] = {
            "random_exact": random_rate,
            "zero_generator": evaluate(ZeroGenerator(), sets[name], CONFIG),
            "model_a": learned,
            "model_a_minus_random": learned["valid_solution_rate"] - random_rate,
        }
        # The exact rate, checked by actually drawing random permutations.
        A, B = sets[name]["A"], sets[name]["B"]
        draws = [valid_solution_rate(A, B, torch.stack([torch.eye(N)[torch.randperm(N)] for _ in A]))
                 for _ in range(50)]
        result[name]["random_simulated"] = sum(draws) / len(draws)
    return result


def oracle(eval_set):
    """D2. Also measures how well every training path can be reconstructed."""
    target = to_signed_permutation(eval_set["P"])
    Q0 = eval_set["Q0"]
    omega = skew_matrix_log(Q0.transpose(1, 2) @ target)  # raises if any log is invalid
    # eval_set has one path per sample so that the oracle's output fits. Its loss
    # is meaningless because those paths have other starts, so it is dropped.
    result = evaluate(Oracle(omega), eval_set, CONFIG)
    result.pop("flow_matching_loss")
    result.pop("loss_by_time_quarter")
    result["max_reconstruction_error"] = (interpolate(Q0, omega, 1.0) - target).abs().max().item()
    return result


def overfit_fixed_paths(sample, num_paths=64, steps=3000):
    """D3, experiment A: a small fixed set of (Q_t, t, Omega) targets."""
    torch.manual_seed(0)
    path = make_path(stack([sample] * num_paths))
    model = DoubleBracketFM(N)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    curve = []
    for step in range(steps + 1):
        loss = (predict(model, path) - path["omega"]).square().mean()
        if step % 500 == 0:
            curve.append([step, loss.item()])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return {"train_loss_curve": curve}


def overfit_random_starts(sample, steps=3000):
    """D3, experiment B: one fixed (A, B, P), but new starts and times every step."""
    torch.manual_seed(0)
    model = DoubleBracketFM(N)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    validation = make_eval_set([sample] * 512, seed=5)
    loader = [stack([sample] * 128)] * 100  # 100 updates per epoch
    curve = []
    for epoch in range(steps // 100):
        loss = train_one_epoch(model, loader, optimizer, CONFIG)["flow_matching"]
        if (epoch + 1) % 5 == 0:
            curve.append([100 * (epoch + 1), loss, held_out_loss(model, validation)["flow_matching_loss"]])
    return {"curve_step_train_val": curve, "validation": evaluate(model, validation, CONFIG)}


def condition_test(model, eval_set):
    """D4. Scores always use the true graphs; only the model's input changes."""
    A, B = eval_set["A"], eval_set["B"]
    order = torch.randperm(len(A), generator=torch.Generator().manual_seed(0))
    conditions = {"correct": None, "shuffled": (A[order], B[order]),
                  "zero": (torch.zeros_like(A), torch.zeros_like(B))}
    return {name: evaluate(model, eval_set, CONFIG, c) for name, c in conditions.items()}


def main():
    train = GraphPairDataset(256, N, 0.5, 42).samples
    test = GraphPairDataset(64, N, 0.5, 43).samples
    fresh = GraphPairDataset(1024, N, 0.5, 44).samples  # 64 pairs are too few
    samples = {"train": train, "test": test, "test_large": fresh}
    sets = {name: make_eval_set(s, seed=i) for i, (name, s) in enumerate(samples.items())}

    perms = all_permutations(N)
    least = min(canonical_code_and_automorphisms(s["A"], perms)[1] for s in fresh)
    print("smallest |Aut| among four-node graphs:", least)

    model, history = train_original(train)
    result = {"config": CONFIG, "smallest_automorphism_group": least, "history": history}
    print("D1"); result["D1_baselines"] = baselines(sets, samples, model)
    print("D2"); result["D2_oracle"] = oracle(make_eval_set(fresh, seed=2, paths_per_sample=1))
    print("D3"); result["D3_fixed_paths"] = overfit_fixed_paths(train[0])
    result["D3_random_starts"] = [overfit_random_starts(s) for s in train[:3]]
    print("D4"); result["D4_condition"] = condition_test(model, sets["test_large"])
    result["D4_condition_train"] = condition_test(model, sets["train"])
    save("diagnostics", result)

    for name, d in result["D1_baselines"].items():
        z, m = d["zero_generator"], d["model_a"]
        print(f"D1 {name}: random {d['random_exact']:.4f} (simulated {d['random_simulated']:.4f})"
              f" zero {z['valid_solution_rate']:.4f} FM {z['flow_matching_loss']:.4f}"
              f" | A {m['valid_solution_rate']:.4f}+-{m['valid_standard_error']:.4f}"
              f" FM {m['flow_matching_loss']:.4f}")
    print("D2", result["D2_oracle"])
    print("D3A", result["D3_fixed_paths"])
    for d in result["D3_random_starts"]:
        print("D3B", d["curve_step_train_val"][-1], d["validation"])
    for key in ("D4_condition", "D4_condition_train"):
        for name, d in result[key].items():
            print(key, name, round(d["flow_matching_loss"], 3), round(d["valid_solution_rate"], 3),
                  [round(x, 3) for x in d["loss_by_time_quarter"]])


if __name__ == "__main__":
    main()
