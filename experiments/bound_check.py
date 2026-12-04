"""Question 1: check the lower bound on the pure double-bracket loss.

With repeated eigenvalues, a pure bracket is zero wherever lambda_i = lambda_j. So its
loss is at least the mean of Omega_ij^2 over those entries (same scale as the loss).
"""

import torch

import campaign as cp
from evaluation import source, trained
from models import make_spectrum
from pipeline import predict
from train_research import data_for

NAMES = [f"{base}_{strategy}" for strategy in ("fixed", "nearest") for base in (
    "E1_direct", "E2_bracket_distinct", "E4_bracket_repeated", "E5_hybrid_repeated")]
HYBRID_DISTINCT = ["T2_CD_fixed", "T4_CD_nearest"]  # these two are E3


def main():
    campaign = cp.current_campaign()
    jobs = [("expressivity", n) for n in NAMES] + [("signed_targets", n) for n in HYBRID_DISTINCT]
    for experiment, name in jobs:
        for seed, model, config, path in trained(experiment, name):
            if cp.completed(campaign, "expressivity", f"bound_{name}", seed):
                continue
            with cp.run(campaign, "expressivity", f"bound_{name}", seed,
                        {**config, **source(path)}) as run_path:
                lam = make_spectrum(config["n"], "repeated")
                blocked = lam[:, None] == lam[None, :]  # the same entries for every model
                result = {"spectrum": config["spectrum"], "model_type": config["model_type"],
                          "target_strategy": config["target_strategy"],
                          "parameters": cp.read_json(path / "metadata.json")["parameters"]}
                for split, eval_set in data_for(config)["sets"].items():
                    data = eval_set["path"]
                    with torch.no_grad():
                        error = (predict(model, data) - data["omega"]).square()
                    # All sums are divided by n^2, like the training loss.
                    n2 = config["n"] ** 2
                    result[split] = {
                        "loss": error.sum(dim=(1, 2)).mean().item() / n2,
                        "loss_blocked": error[:, blocked].sum(dim=1).mean().item() / n2,
                        "loss_allowed": error[:, ~blocked].sum(dim=1).mean().item() / n2,
                        "bound": data["omega"].square()[:, blocked].sum(dim=1).mean().item() / n2,
                        "zero_loss": data["omega"].square().mean().item()}
                applies = config["spectrum"] == "repeated" and config["model_type"] == "double_bracket"
                result["bound_holds"] = (not applies) or all(
                    result[s]["loss"] >= result[s]["bound"] - 1e-6 for s in ("train", "val", "test"))
                cp.write_json(run_path / "metrics.json", result)
                print(result)


if __name__ == "__main__":
    main()
