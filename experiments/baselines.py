"""Non-learned baselines on the six-node test graphs the learned models use."""

import torch

from common import BASE, load_data, save
from data import random_valid_rate
from features import structural_cost
from geometry import project_to_permutation
from metrics import exact_match_accuracy, node_matching_accuracy, valid_solution_rate
from pipeline import evaluate


class ZeroGenerator(torch.nn.Module):
    def forward(self, Q, A, B, t):
        return torch.zeros_like(Q)


def baselines(config):
    data = load_data(config)
    test = data["test"]
    A, B, P = test["A"], test["B"], test["P"]
    # The Hungarian solver maximizes, so turn the cost into a positive score.
    cost = structural_cost(A, B, data["scale"])
    P_cost = project_to_permutation(cost.max() - cost)
    return {
        "random_exact": random_valid_rate(data["test_samples"]),
        "zero_generator": evaluate(ZeroGenerator(), test, config),
        "hungarian_on_C": {"valid_solution_rate": valid_solution_rate(A, B, P_cost),
                           "exact_match_accuracy": exact_match_accuracy(P_cost, P),
                           "node_matching_accuracy": node_matching_accuracy(P_cost, P)},
    }


if __name__ == "__main__":
    unique = {**BASE, "dataset": "unique", "split": "pair"}
    n4 = {**BASE, "n": 4, "split": "pair", "num_train": 1024, "num_val": 256, "num_test": 256}
    result = {"n6": baselines(BASE), "unique6": baselines(unique), "n4": baselines(n4),
              "unique8": baselines({**BASE, "n": 8, "dataset": "unique"})}
    save("baselines", result)
    for name, r in result.items():
        print(name, "random", r["random_exact"], "zero", r["zero_generator"]["valid_solution_rate"],
              "FM", r["zero_generator"]["flow_matching_loss"], "Hungarian on C", r["hungarian_on_C"])
