"""Question 2: do noisy dynamics on SO(n) gather near permutation matrices?

S1-S3 start from random matrices, S4-S6 from Model A endpoints. Each has a version
with no refinement, plain descent, and descent with noise.
"""

import argparse
import time

import numpy as np
import torch

import campaign as cp
import metrics
from energy import energies, refine
from evaluation import pair_info, sample_rows, source, trained, valid_permutations
from geometry import nearest_signed_target, project_to_permutation
from pipeline import sample
from train_research import data_for

STEPS = 200
# Step sizes and energy weights are picked by plain descent, temperatures by noisy runs.
STEP_SIZES, BETAS = (0.25, 0.5, 1.0), (0.1, 0.5)
TEMPERATURES = (0.0003, 0.001, 0.003, 0.01, 0.03)
SCHEDULES = ("fixed", "anneal")


def nearest_valid_distance(Q, eval_set, *, valid_sets=None):
    """Distance from each Q to the closest valid signed permutation in SO(n)."""
    if valid_sets is None:
        valid_sets = (valid_permutations(A, B) for A, B in zip(eval_set["A"], eval_set["B"]))
    best = []
    for q, valid in zip(Q, valid_sets):
        closest_lifts = nearest_signed_target(q.expand_as(valid), valid)
        best.append(torch.linalg.matrix_norm(q - closest_lifts).min())
    return torch.stack(best)


def valid_rate(Q, eval_set):
    P = project_to_permutation(Q)
    return metrics.valid_solution_rate(eval_set["A"].double(), eval_set["B"].double(), P)


def refined(Q, eval_set, settings, seed, record=None):
    return refine(Q, eval_set["A"], eval_set["B"], settings,
                  torch.Generator().manual_seed(seed), record)


def choose_settings(starts, eval_set):
    """All choices use validation pairs only. Every start type gets its own choice."""
    chosen, trials = {}, []
    for start_name, Q0 in starts.items():
        best = None
        for h in STEP_SIZES:
            for beta in BETAS:
                settings = {"refine_step_size": h, "refine_steps": STEPS, "beta": beta}
                rate = valid_rate(refined(Q0, eval_set, settings, 0), eval_set)
                trials.append({"start": start_name, "kind": "deterministic", **settings, "valid": rate})
                if best is None or rate > best[0]:
                    best = (rate, settings)
        chosen[start_name, "deterministic"] = best[1]
        base, best = best[1], None
        for schedule in SCHEDULES:
            for T in TEMPERATURES:
                settings = {**base, "temperature": T, "schedule": schedule}
                rate = valid_rate(refined(Q0, eval_set, settings, 0), eval_set)
                trials.append({"start": start_name, "kind": "stochastic", **settings, "valid": rate})
                if best is None or rate > best[0]:
                    best = (rate, settings)
        chosen[start_name, "stochastic"] = best[1]
    return chosen, trials


def run_seed(campaign, experiment, name, seed, model, config, model_path):
    run_config = {**config, **source(model_path), "refine_steps": STEPS,
                  "step_sizes": STEP_SIZES, "betas": BETAS, "temperatures": TEMPERATURES}
    with cp.run(campaign, "stochastic", name, seed, run_config) as path:
        sets = data_for(config)["sets"]

        def starting_points(eval_set):
            Q, _ = sample(model, eval_set["A"], eval_set["B"], config, Q0=eval_set["Q0"])
            return {"random": eval_set["Q0"], "model": Q}

        chosen, trials = choose_settings(starting_points(sets["val"]), sets["val"])
        cp.write_csv(path / "validation_search.csv", trials)
        print(chosen)

        test = sets["test"]
        info = pair_info(config, "test")
        A, B = test["A"].double(), test["B"].double()
        start_time = time.perf_counter()
        starts = starting_points(test)
        model_seconds = time.perf_counter() - start_time
        rows, summary, curves, endpoints = [], {}, [], {}
        for s, (start_name, Q0) in enumerate(starts.items()):
            for r, kind in enumerate(("none", "deterministic", "stochastic")):
                label = f"S{3 * s + r + 1}"
                settings = chosen.get((start_name, kind), {"beta": 0.1})

                def record(step, Q, label=label, beta=settings["beta"]):
                    graph, perm = energies(Q, A, B)
                    curves.append({"group": label, "step": step, "graph": graph.mean().item(),
                                   "perm": perm.mean().item()})

                clock = time.perf_counter()
                Q = Q0 if kind == "none" else refined(Q0, test, settings, 100 + seed, record)
                seconds = time.perf_counter() - clock + (model_seconds if s else 0)
                P = project_to_permutation(Q)
                graph, perm = energies(Q, A, B)
                distance_valid = nearest_valid_distance(Q, test)
                endpoints[label] = Q.numpy()
                group = sample_rows(info, Q, P, test, seed, seconds, group=label)
                for k, row in enumerate(group):
                    row.update(nearest_valid_distance=distance_valid[k].item(),
                               graph_energy=graph[k].item(), perm_energy=perm[k].item())
                rows += group
                summary[label] = {
                    "start": start_name, "refinement": kind, "settings": settings,
                    "valid": float(np.mean([x["valid_solution"] for x in group])),
                    "distance_mean": float(np.mean([x["signed_permutation_distance"] for x in group])),
                    "concentration": {str(e): float(np.mean(
                        [x["signed_permutation_distance"] <= e for x in group]))
                        for e in (0.1, 0.25, 0.5, 1.0)},
                    "valid_concentration": {str(e): (distance_valid <= e).double().mean().item()
                                            for e in (0.1, 0.25, 0.5, 1.0)},
                    "graph_energy": graph.mean().item(), "perm_energy": perm.mean().item(),
                    "orthogonality_max": metrics.orthogonality_error(Q).max().item(),
                    "seconds": seconds}
                print(label, summary[label])

        # How temperature changes concentration, at fixed settings, on test pairs.
        # Nothing is chosen from this: it only shows the trend.
        sweep = []
        for start_name, Q0 in starts.items():
            base = chosen[start_name, "deterministic"]
            for schedule in SCHEDULES:
                for T in (0.0,) + TEMPERATURES:
                    Q = refined(Q0, test, {**base, "temperature": T, "schedule": schedule}, 7)
                    P = project_to_permutation(Q)
                    d = metrics.signed_permutation_distance(Q, P)
                    sweep.append({"start": start_name, "schedule": schedule, "temperature": T,
                                  "seed": seed, "valid": valid_rate(Q, test), "distance": d.mean().item(),
                                  "within_0.5": (d <= 0.5).double().mean().item(),
                                  "within_0.25": (d <= 0.25).double().mean().item()})
        cp.write_csv(path / "sample_results.csv", rows)
        cp.write_csv(path / "energy_curves.csv", curves)
        cp.write_csv(path / "temperature_sweep.csv", sweep)
        cp.write_json(path / "metrics.json", summary)
        np.savez_compressed(path / "endpoints.npz", **endpoints)


def mixing_check(campaign):
    """Slow mixing, on 3-node graphs where the exact average energy is known."""
    if cp.completed(campaign, "stochastic", "mixing_check", 0):
        return
    A = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0.0]]).double()[None]
    from geometry import sample_so
    config = {"beta": 0.5, "refine_step_size": 0.05, "chains": 4000, "seed": 0}
    with cp.run(campaign, "stochastic", "mixing_check", 0, config) as path:
        def total(Q):
            graph, perm = energies(Q, A, A)
            return graph + 0.5 * perm
        torch.manual_seed(0)
        haar = sample_so(3, 200000)
        rows = []
        for T in (0.02, 0.05, 0.1, 0.3):
            weights = torch.softmax(-total(haar) / T, dim=0)
            exact = (weights * total(haar)).sum().item()
            for start in ("random", "gibbs"):
                Q = sample_so(3, 4000) if start == "random" else \
                    haar[torch.multinomial(weights, 4000, replacement=True)]
                generator = torch.Generator().manual_seed(1)
                for block in range(1, 7):
                    Q = refine(Q, A, A, {**config, "refine_steps": 500, "temperature": T}, generator)
                    rows.append({"temperature": T, "start": start, "time": 25 * block,
                                 "mean_energy": total(Q).mean().item(), "exact": exact})
        cp.write_csv(path / "mixing.csv", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="signed_targets")
    parser.add_argument("--model", default="T1_C_fixed")
    args = parser.parse_args()
    campaign = cp.current_campaign()
    mixing_check(campaign)
    for seed, model, config, path in trained(args.experiment, args.model):
        if not cp.completed(campaign, "stochastic", args.model, seed):
            run_seed(campaign, args.experiment, args.model, seed, model, config, path)


if __name__ == "__main__":
    main()


def fairness_check():
    """Does a random start catch up with twice as many descent steps? (Test data, reported only.)"""
    campaign = cp.current_campaign()
    for seed, model, config, path in trained("signed_targets", "T1_C_fixed"):
        if cp.completed(campaign, "stochastic", "fairness_random_400_steps", seed):
            continue
        settings = cp.read_json(cp.completed(campaign, "stochastic", "T1_C_fixed", seed)
                                / "metrics.json")["S2"]["settings"]
        with cp.run(campaign, "stochastic", "fairness_random_400_steps", seed,
                    {**config, **source(path), **settings, "refine_steps": 400}) as run_path:
            test = data_for(config)["sets"]["test"]
            result = {}
            for steps in (200, 400, 800):
                start = time.perf_counter()
                Q = refined(test["Q0"], test, {**settings, "refine_steps": steps}, 100 + seed)
                result[steps] = {"valid": valid_rate(Q, test), "seconds": time.perf_counter() - start}
            cp.write_json(run_path / "metrics.json", result)
            print(result)
