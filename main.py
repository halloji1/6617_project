"""Minimal end-to-end example: data -> training -> sampling -> evaluation."""

import numpy as np
import torch

from data import make_dataloaders
from metrics import valid_solution_rate
from models import DoubleBracketFM
from pipeline import evaluate, make_eval_set, sample, train_one_epoch

config = {
    "n": 4,
    "edge_probability": 0.5,
    "num_train": 256,
    "num_test": 64,
    "batch_size": 32,
    "hidden_dim": 64,
    "learning_rate": 1e-3,
    "epochs": 5,
    "integration_steps": 20,
    "seed": 42,
    "device": "cpu",
}


def main():
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    train_loader, test_loader = make_dataloaders(config)
    model = DoubleBracketFM(config["n"], config["hidden_dim"]).to(config["device"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])

    print("Training")
    for epoch in range(config["epochs"]):
        loss = train_one_epoch(model, train_loader, optimizer, config)["total"]
        print(f"  epoch {epoch + 1}: loss = {loss:.4f}")

    print("\nTest metrics")
    test_set = make_eval_set(test_loader.dataset.samples, seed=config["seed"] + 2)
    for name, value in evaluate(model, test_set, config).items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4g}")

    # One test example, with a batch dimension of 1. This is a fresh sample.
    example = test_loader.dataset[0]
    A, B, P_true = example["A"][None], example["B"][None], example["P"]
    _, P_pred = sample(model, A, B, config)
    P_pred = P_pred.cpu()

    print("\nExample")
    for name, M in [("A", A[0]), ("B", B[0]), ("True P", P_true), ("Predicted P", P_pred[0])]:
        print(f"{name}:\n{M.int().numpy()}")
    print(f"Valid solution: {valid_solution_rate(A, B, P_pred) == 1.0}")


if __name__ == "__main__":
    main()
