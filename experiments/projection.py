"""Phases I and II: graph-level analysis and graph-aware recovery, without training."""

import time

import torch

import campaign as cp
from evaluation import matching_inputs, pair_info, sample_rows, source, trained
from geometry import compatible_projection, graph_aware_projection, project_to_permutation
from pipeline import sample

GAMMAS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
MODELS = [("signed_targets", "T1_C_fixed"), ("reference", "old_n6_final_Q"),
          ("signed_targets", "T2_CD_fixed"), ("signed_targets", "T4_CD_nearest"),
          ("expressivity", "E1_direct_fixed"), ("new_split", "T1_C_fixed"),
          ("new_split", "direct_C_fixed")]


def timed(function):
    start = time.perf_counter()
    value = function()
    return value, time.perf_counter() - start


def baseline_rows(config, split, seed):
    """P1-P3: no model."""
    eval_set, C, mask = matching_inputs(config, split)
    info = pair_info(config, split)
    generator = torch.Generator().manual_seed(1000 + seed)
    rows = []
    P1, s = timed(lambda: project_to_permutation(C.amax() - C).double())
    rows += sample_rows(info, None, P1, eval_set, seed, s, method="P1_hungarian_on_C")
    P2, s = timed(lambda: compatible_projection(
        torch.rand(C.shape, generator=generator, dtype=torch.float64), mask))
    rows += sample_rows(info, None, P2, eval_set, seed, s, method="P2_random_scores_mask")
    P3, s = timed(lambda: uniform_compatible(mask, generator))
    rows += sample_rows(info, None, P3, eval_set, seed, s, method="P3_uniform_compatible")
    return rows


def uniform_compatible(mask, generator):
    """One uniformly random compatible permutation per pair, by enumeration."""
    from data import all_permutations
    n = mask.shape[-1]
    perms = torch.from_numpy(all_permutations(n))
    result = []
    for m in mask:
        allowed = perms[m[torch.arange(n), perms].all(dim=1)]
        pick = torch.randint(len(allowed), (1,), generator=generator)
        result.append(torch.eye(n, dtype=torch.float64)[allowed[pick[0]]])
    return torch.stack(result)


def model_outputs(model, config, split):
    eval_set, C, mask = matching_inputs(config, split)
    (Q, P), seconds = timed(
        lambda: sample(model, eval_set["A"], eval_set["B"], config, Q0=eval_set["Q0"]))
    return eval_set, C, mask, Q, P.double(), seconds


def choose_gamma(model, config):
    """The gamma with the best valid rate on validation data."""
    eval_set, C, mask, Q, P, _ = model_outputs(model, config, "val")
    rates = {}
    for gamma in GAMMAS:
        P = graph_aware_projection(Q, C, gamma)
        error = (eval_set["B"] - P @ eval_set["A"].double() @ P.transpose(1, 2)).abs().amax((1, 2))
        rates[gamma] = (error == 0).double().mean().item()
    return max(rates, key=rates.get), rates


def main():
    campaign = cp.current_campaign()
    from train_research import BASE
    for data_seed in (0, 1):
        config = {**BASE, "seed_data": data_seed}
        for seed in range(3):
            name = f"baselines_data{data_seed}"
            if cp.completed(campaign, "projection", name, seed):
                continue
            with cp.run(campaign, "projection", name, seed, {**config, "seed": seed}) as path:
                for split in ("train", "val", "test"):
                    cp.write_csv(path / f"sample_results_{split}.csv",
                                 baseline_rows(config, split, seed))

    for experiment, name in MODELS:
        for seed, model, config, model_path in trained(experiment, name):
            run_name = name if experiment != "new_split" else "new_split_" + name
            if cp.completed(campaign, "projection", run_name, seed):
                continue
            with cp.run(campaign, "projection", run_name, seed,
                        {**config, **source(model_path), "projection_gammas": GAMMAS}) as path:
                gamma, rates = choose_gamma(model, config)
                cp.write_json(path / "metrics.json", {"gamma": gamma, "validation_rates": rates})
                for split in ("train", "val", "test"):
                    eval_set, C, mask, Q, P4, s = model_outputs(model, config, split)
                    info = pair_info(config, split)
                    P5, s5 = timed(lambda: graph_aware_projection(Q, C, gamma))
                    P6, s6 = timed(lambda: compatible_projection(Q.abs(), mask))
                    rows = sample_rows(info, Q, P4, eval_set, seed, s, method="P4_plain")
                    rows += sample_rows(info, Q, P5, eval_set, seed, s + s5, method="P5_soft")
                    rows += sample_rows(info, Q, P6, eval_set, seed, s + s6, method="P6_hard")
                    cp.write_csv(path / f"sample_results_{split}.csv", rows)
                print("gamma", gamma, rates)


if __name__ == "__main__":
    main()
