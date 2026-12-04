"""Helpers shared by the experiment scripts."""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results" / "learning_diagnostics"

from data import make_splits, stack  # noqa: E402
from features import fit_feature_scale  # noqa: E402
from models import build_model, count_parameters, matched_hidden_dim  # noqa: E402
from pipeline import evaluate, fit, make_eval_set  # noqa: E402

BASE = {
    "n": 6, "edge_probability": 0.5, "num_train": 2048, "num_val": 256, "num_test": 512,
    "dataset": "general", "split": "structure", "seed_data": 0,
    "batch_size": 128, "hidden_dim": 128, "hidden_layers": 3, "learning_rate": 1e-3,
    "epochs": 200, "val_every": 10, "integration_steps": 20, "device": "cpu", "seed": 42,
    "model_type": "hybrid", "conditioning": "raw", "loss_type": "flow_matching",
}


def save(name, result):
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / f"{name}.json").exists():
        raise FileExistsError(f"{name}.json already exists and must not be overwritten")
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2))


def load_data(config):
    train, val, test = make_splits(config)
    return {"train": train, "val": make_eval_set(val, seed=1), "test": make_eval_set(test, seed=2),
            "train_eval": make_eval_set(train[:512], seed=3), "test_samples": test,
            "scale": fit_feature_scale(stack(train)["A"])}


def train_and_evaluate(config, data, return_model=False):
    """One run. Test results are only reported, never used to choose settings."""
    torch.manual_seed(config["seed"])
    model = build_model(config, data["scale"])
    history = fit(model, data["train"], config, data["val"])
    result = {"config": config, "parameters": count_parameters(model), "history": history}
    for name in ("train_eval", "val", "test"):
        result[name] = evaluate(model, data[name], config)
    return (result, model) if return_model else result


# --- Running many configurations, three seeds each -------------------------

from functools import lru_cache  # noqa: E402
from multiprocessing import get_context  # noqa: E402

DATA_KEYS = ("n", "edge_probability", "num_train", "num_val", "num_test", "dataset",
             "split", "seed_data")

# The long training budget, with fresh labels in every batch.
LONG = {**BASE, "epochs": 1500, "val_every": 25, "relabel": True}
SEEDS = (0, 1, 2)


@lru_cache(maxsize=2)
def cached_data(key):
    return load_data(dict(key))


def run_job(job):
    """Run one (name, config, extra_analysis) and save it. Finished runs are skipped."""
    name, config, analysis = job
    path = RESULTS / "runs" / f"{name}_seed{config['seed']}.json"
    if path.exists():
        return
    torch.set_num_threads(1)
    data = cached_data(tuple((key, config[key]) for key in DATA_KEYS))
    result, model = train_and_evaluate(config, data, return_model=True)
    if analysis is not None:
        result["analysis"] = analysis(model, data, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    print("finished", path.stem, round(result["test"]["valid_solution_rate"], 3), flush=True)


def run_all(configs, analyses={}, workers=7):
    """configs: {name: config}; each is run once per seed."""
    jobs = [(name, {**config, "seed": seed}, analyses.get(name))
            for seed in SEEDS for name, config in configs.items()]
    with get_context("spawn").Pool(workers, maxtasksperchild=None) as pool:
        for _ in pool.imap_unordered(run_job, jobs, chunksize=1):
            pass


def matched(config):
    """Give a single-head model about as many parameters as the hybrid."""
    return {**config, "hidden_dim": matched_hidden_dim(config)}
