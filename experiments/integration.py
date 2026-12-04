"""Question 3: compare integration steps, with the trained model and on their own."""

import argparse
import copy
import time

import numpy as np
import torch

import campaign as cp
import metrics
from evaluation import pair_info, sample_rows, source, trained
from geometry import project_to_permutation, random_skew, sample_so
from integrators import cayley_step, euler_step, exponential_step, givens_step
from pipeline import sample
from train_research import data_for

STEP_COUNTS = (5, 10, 20, 50, 100)
METHODS = {"euler": euler_step, "exponential": exponential_step, "cayley": cayley_step,
           "givens_full": givens_step,
           "givens_top5": lambda Q, omega, dt: givens_step(Q, omega, dt, keep=5)}


def integrate(model, eval_set, config, steps, step, Q0=None):
    """Network in float64, so that rounding does not hide the integration error."""
    return sample(model, eval_set["A"], eval_set["B"], {**config, "integration_steps": steps},
                  Q0=eval_set["Q0"] if Q0 is None else Q0, step=step, model_dtype=torch.float64)


def end_to_end(campaign, name, seed, model, config, model_path, split):
    run_name = f"{name}_{split}"
    if cp.completed(campaign, "integration", run_name, seed):
        return
    with cp.run(campaign, "integration", run_name, seed, {**config, **source(model_path)}) as path:
        model = copy.deepcopy(model).double()
        eval_set = data_for(config)["sets"][split]
        info = pair_info(config, split)
        reference = {k: integrate(model, eval_set, config, k, exponential_step)[0]
                     for k in (800, 1600)}
        # Samples near a decision boundary amplify tiny differences, so report quantiles.
        gap = torch.linalg.matrix_norm(reference[800] - reference[1600])
        result = {"reference_gap_mean": gap.mean().item(), "reference_gap_median": gap.median().item(),
                  "reference_gap_95": gap.quantile(0.95).item(), "rows": []}
        rows = []
        for method, step in METHODS.items():
            for count in STEP_COUNTS:
                times = []
                for _ in range(4):
                    start = time.perf_counter()
                    Q, P = integrate(model, eval_set, config, count, step)
                    times.append(time.perf_counter() - start)
                seconds = float(np.median(times[1:]))  # the first run is a warm-up
                error = torch.linalg.matrix_norm(Q - reference[1600])
                group = sample_rows(info, Q, P, eval_set, seed, seconds, method=method, steps=count)
                rows += group
                result["rows"].append({
                    "method": method, "steps": count, "network_calls": count, "seconds": seconds,
                    "valid": float(np.mean([r["valid_solution"] for r in group])),
                    "error_mean": error.mean().item(), "error_median": error.median().item(),
                    "orthogonality_mean": metrics.orthogonality_error(Q).mean().item(),
                    "orthogonality_max": metrics.orthogonality_error(Q).max().item(),
                    "distance": metrics.signed_permutation_distance(
                        Q, project_to_permutation(Q)).mean().item()})
                print(result["rows"][-1])
        cp.write_csv(path / "sample_results.csv", rows)
        cp.write_json(path / "metrics.json", result)


def scaling(campaign):
    """Time one step on random matrices: no network involved."""
    if cp.completed(campaign, "integration", "scaling", 0):
        return
    config = {"sizes": [8, 16, 32, 64, 128], "batch": 16, "repeats": 15, "warmup": 3,
              "generator_norm": 1.0, "dt": 0.05, "threads": 1, "seed": 0}
    with cp.run(campaign, "integration", "scaling", 0, config) as path:
        torch.set_num_threads(1)
        rows, raw = [], {}
        for n in config["sizes"]:
            torch.manual_seed(n)
            Q = sample_so(n, config["batch"])
            omega = random_skew(config["batch"], n)
            omega = omega / torch.linalg.matrix_norm(omega)[:, None, None]
            exact = exponential_step(Q, omega, config["dt"])
            entries = n * (n - 1) // 2
            methods = {"exponential": (exponential_step, entries), "cayley": (cayley_step, entries),
                       "givens_full": (givens_step, entries)}
            for share in (0.1, 0.25):
                keep = max(1, round(share * entries))
                methods[f"givens_top{int(100 * share)}pct"] = (
                    lambda Q, w, dt, keep=keep: givens_step(Q, w, dt, keep), keep)
            for method, (step, keep) in methods.items():
                times = []
                for k in range(config["warmup"] + config["repeats"]):
                    start = time.perf_counter()
                    result = step(Q, omega, config["dt"])
                    times.append(time.perf_counter() - start)
                times = np.array(times[config["warmup"]:])
                raw[f"{method}_{n}"] = times
                rows.append({"method": method, "n": n, "kept_entries": keep, "total_entries": entries,
                             "milliseconds_per_matrix": 1e3 * np.median(times) / config["batch"],
                             "ms_iqr": 1e3 * float(np.subtract(*np.percentile(times, [75, 25])))
                             / config["batch"],
                             "step_error": torch.linalg.matrix_norm(result - exact).mean().item(),
                             "orthogonality_error": metrics.orthogonality_error(result).max().item()})
                print(rows[-1])
        # Choosing the largest entries costs time too, before any rotation is applied.
        for n in config["sizes"]:
            x = torch.randn(config["batch"], n * (n - 1) // 2).double()
            k = max(1, x.shape[1] // 10)
            times = []
            for _ in range(20):
                start = time.perf_counter()
                x.abs().topk(k, dim=1).indices.sort(dim=1)
                times.append(time.perf_counter() - start)
            rows.append({"method": "selection_only_top10pct", "n": n, "kept_entries": k,
                         "milliseconds_per_matrix": 1e3 * np.median(times[5:]) / config["batch"]})
        cp.write_csv(path / "scaling.csv", rows)
        np.savez_compressed(path / "raw_times.npz", **raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="signed_targets")
    parser.add_argument("--model", default="T1_C_fixed")
    args = parser.parse_args()
    campaign = cp.current_campaign()
    scaling(campaign)
    for seed, model, config, path in trained(args.experiment, args.model):
        end_to_end(campaign, args.model, seed, model, config, path, "test")


if __name__ == "__main__":
    main()
