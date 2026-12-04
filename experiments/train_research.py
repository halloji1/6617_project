"""Train the research models (phases III and IV). Finished runs are skipped;
interrupted runs continue from their last checkpoint.

    python experiments/train_research.py GROUP [--seeds 0 1 2] [--workers 7]
"""

import argparse
import time
from functools import lru_cache
from multiprocessing import get_context

import torch

import campaign as cp
from data import canonical_code_and_automorphisms, all_permutations, make_splits, stack
from features import fit_feature_scale
from models import build_model, count_parameters, matched_hidden_dim
from pipeline import evaluate, fit, make_eval_set

BASE = {
    "n": 6, "edge_probability": 0.5, "num_train": 2048, "num_val": 256, "num_test": 512,
    "dataset": "general", "split": "structure", "seed_data": 0,
    "batch_size": 128, "hidden_dim": 256, "hidden_layers": 3, "learning_rate": 1e-3,
    "optimizer": "AdamW", "epochs": 3000, "val_every": 25, "relabel": True,
    "integration_steps": 20, "device": "cpu", "model_type": "hybrid",
    "conditioning": "structural_and_residual", "symmetric_state": "X", "spectrum": "unit",
    "loss_type": "flow_matching", "target_strategy": "fixed",
}
C, CD = "structural", "structural_and_residual"


def matched(**changes):
    """A single-head model with about as many parameters as the hybrid."""
    config = {**BASE, **changes}
    return {**config, "hidden_dim": matched_hidden_dim(config)}


def groups():
    near = {"target_strategy": "nearest_sign"}
    return {
        "reference": ("reference", {"old_n6_final_Q": {**BASE, "symmetric_state": "Q"}}),
        "targets": ("signed_targets", {
            "T1_C_fixed": {**BASE, "conditioning": C},
            "T2_CD_fixed": BASE,  # the same as the old n6_final_original_X
            "T3_C_nearest": {**BASE, **near, "conditioning": C},
            "T4_CD_nearest": {**BASE, **near},
        }),
        # E3 is T2 (fixed) and T4 (nearest).
        "expressivity_fixed": ("expressivity", {
            "E1_direct_fixed": matched(model_type="direct"),
            "E2_bracket_distinct_fixed": matched(model_type="double_bracket"),
            "E4_bracket_repeated_fixed": matched(model_type="double_bracket", spectrum="repeated"),
            "E5_hybrid_repeated_fixed": {**BASE, "spectrum": "repeated"},
        }),
        "expressivity_nearest": ("expressivity", {
            "E1_direct_nearest": matched(model_type="direct", **near),
            "E2_bracket_distinct_nearest": matched(model_type="double_bracket", **near),
            "E4_bracket_repeated_nearest": matched(
                model_type="double_bracket", spectrum="repeated", **near),
            "E5_hybrid_repeated_nearest": {**BASE, "spectrum": "repeated", **near},
        }),
        # Chosen on validation data: T1 (X-conditioned Model A, C only, fixed sign).
        "longer": ("longer", {"T1_C_fixed_6000": {**BASE, "conditioning": C, "epochs": 6000}}),
        # A new graph split (seed_data=1), used only for the final check.
        "new_split": ("new_split", {
            "T1_C_fixed": {**BASE, "conditioning": C, "seed_data": 1},
            "direct_C_fixed": matched(model_type="direct", conditioning=C, seed_data=1),
        }),
    }


DATA_KEYS = ("n", "edge_probability", "num_train", "num_val", "num_test", "dataset",
             "split", "seed_data")


@lru_cache(maxsize=4)
def load_data(key, target_strategy):
    """Splits and fixed evaluation sets: the same seeds as in the first campaign."""
    train, val, test = make_splits(dict(key))
    sets = {name: make_eval_set(samples, seed, target_strategy=target_strategy)
            for name, samples, seed in
            (("train", train[:512], 3), ("val", val, 1), ("test", test, 2))}
    return {"samples": {"train": train, "val": val, "test": test}, "sets": sets,
            "scale": fit_feature_scale(stack(train)["A"])}


def data_for(config):
    return load_data(tuple((key, config[key]) for key in DATA_KEYS), config["target_strategy"])


@lru_cache(maxsize=4)
def structure_codes(key, split):
    samples = load_data(key, "fixed")["samples"][split]
    perms = all_permutations(dict(key)["n"])
    return [canonical_code_and_automorphisms(s["A"], perms) for s in samples]


def load_model(run_path, which="best"):
    """Rebuild a trained model. Returns (model, config)."""
    config = cp.read_json(run_path / "config.json")
    model = build_model(config, data_for(config)["scale"])
    model.load_state_dict(torch.load(run_path / f"checkpoint_{which}.pt", weights_only=False)["model"])
    return model.eval(), config


def train_job(job):
    campaign_name, experiment, name, config = job
    campaign = cp.FINAL / campaign_name
    torch.set_num_threads(1)
    if cp.completed(campaign, experiment, name, config["seed"]):
        return
    data = data_for(config)
    with cp.run(campaign, experiment, name, config["seed"], config, resume=True) as path:
        torch.manual_seed(config["seed"])
        model = build_model(config, data["scale"])
        key = tuple((k, config[k]) for k in DATA_KEYS)
        steps = -(-config["num_train"] // config["batch_size"])
        cp.extend_metadata(
            path, parameters=count_parameters(model), architecture=str(model),
            optimizer_steps=steps * config["epochs"],
            data_hashes={s: cp.data_hash(v) for s, v in data["samples"].items()},
            structures={s: len({c for c, _ in structure_codes(key, s)}) for s in data["samples"]},
            sample_counts={s: len(v) for s, v in data["samples"].items()})
        start = time.time()
        history = fit(model, data["samples"]["train"], config, data["sets"]["val"], path)
        cp.write_csv(path / "training_history.csv", history)
        result = {"train_seconds_this_session": time.time() - start}
        for split, eval_set in data["sets"].items():
            result[split] = evaluate(model, eval_set, config)
            omega = eval_set["path"]["omega"]
            result[split]["zero_generator_loss"] = omega.square().mean().item()
        cp.write_json(path / "metrics.json", result)
        print("validation", result["val"]["valid_solution_rate"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", choices=list(groups()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    campaign = cp.current_campaign()
    jobs = []
    for group in args.groups:
        experiment, configs = groups()[group]
        for seed in args.seeds:
            jobs += [(campaign.name, experiment, name, {**config, "seed": seed})
                     for name, config in configs.items()]
    jobs.sort(key=lambda job: job[3]["seed"])
    jobs = [j for j in jobs if not cp.completed(campaign, j[1], j[2], j[3]["seed"])]
    cp.add_pending(campaign, [f"{e}/{n}/seed_{c['seed']}" for _, e, n, c in jobs])
    with get_context("spawn").Pool(args.workers) as pool:
        for _ in pool.imap_unordered(train_job, jobs, chunksize=1):
            pass


if __name__ == "__main__":
    main()
