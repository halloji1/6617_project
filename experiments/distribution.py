"""Phase VII: does the model spread its answers evenly over all valid permutations?

Training pairs get fresh uniform labels, so given (A, B) the correct P is uniform over
the valid permutations. That uniform law is the target.
"""

import argparse
import time

import numpy as np
import torch

import campaign as cp
from energy import refine
from evaluation import pair_info, source, trained, valid_permutations
from features import compatibility_mask, structural_cost
from geometry import compatible_projection, project_to_permutation, sample_so
from pipeline import sample
from train_research import data_for, load_model

DRAWS = 1024
BLOCKS = (1, 4, 16, 64)


def choose_pairs(config, limit=40):
    """Test pairs with 2 to 24 solutions, one per graph structure."""
    pairs, seen = [], set()
    for row in pair_info(config, "test"):
        if 2 <= row["automorphisms"] <= 24 and row["graph_structure_id"] not in seen:
            seen.add(row["graph_structure_id"])
            pairs.append(row)
    return pairs[:limit]


def repeat(M, count):
    return M[None].repeat(count, 1, 1)


def random_permutations(count, n, generator):
    return torch.eye(n, dtype=torch.float64)[torch.rand(count, n, generator=generator).argsort(1)]


def uniform_compatible_draws(mask, count, generator):
    from data import all_permutations
    n = len(mask)
    perms = torch.from_numpy(all_permutations(n))
    allowed = perms[mask[torch.arange(n), perms].all(dim=1)]
    return torch.eye(n, dtype=torch.float64)[allowed[torch.randint(len(allowed), (count,),
                                                                    generator=generator)]]


def scores(P, valid):
    """Metrics of 1024 draws for one pair. valid: all correct permutations."""
    key = lambda M: tuple(M.argmax(dim=-1).tolist())
    correct = {key(v): k for k, v in enumerate(valid)}
    ids = np.array([correct.get(key(p), -1) for p in P])
    counts = np.bincount(ids[ids >= 0], minlength=len(valid))
    m = len(valid)
    valid_total = counts.sum()
    result = {
        "valid_rate": float((ids >= 0).mean()),
        "distinct_valid": int((counts > 0).sum()), "coverage": float((counts > 0).mean()),
        "solutions": m,
        # 1/2 sum |p_hat - p*| over all permutations, invalid ones included.
        "tv": float(0.5 * (np.abs(counts / len(ids) - 1 / m).sum() + (ids < 0).mean())),
        "tv_valid_only": float(0.5 * np.abs(counts / valid_total - 1 / m).sum())
        if valid_total else float("nan"),
    }
    for K in BLOCKS:
        blocks = ids[: len(ids) // K * K].reshape(-1, K)
        # Picking the candidate with the lowest graph error never uses the true P.
        # It finds a solution exactly when the block contains one.
        result[f"best_of_{K}"] = float((blocks >= 0).any(axis=1).mean())
        distinct = [len(set(b[b >= 0])) for b in blocks]
        result[f"coverage_of_{K}"] = float(np.mean(distinct) / m)
    return result, ids


def archived_models(experiment, name, seeds):
    for seed in seeds:
        path = cp.archived_run(experiment, name, seed)
        model, config = load_model(path)
        yield seed, model, config, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="signed_targets")
    parser.add_argument("--model", default="T1_C_fixed")
    parser.add_argument("--seeds", type=int, choices=(0, 1, 2), nargs="+", default=(0, 1, 2))
    parser.add_argument("--replay-archive", action="store_true",
                        help="use frozen archived weights and settings and write to a fresh directory")
    args = parser.parse_args()
    seeds = tuple(dict.fromkeys(args.seeds))
    if args.replay_archive:
        torch.set_num_threads(1)
        campaign = cp.new_campaign(cp.FOLLOW_UP)
        models = archived_models(args.experiment, args.model, seeds)
    else:
        campaign = cp.current_campaign()
        models = trained(args.experiment, args.model, seeds=seeds, campaign=campaign)
    for seed, model, config, model_path in models:
        if cp.completed(campaign, "distribution", args.model, seed):
            continue
        if args.replay_archive:
            stochastic = cp.archived_run("stochastic", args.model, seed)
            saved = cp.archived_run("distribution", args.model, seed) / "draws.npz"
        else:
            stochastic = cp.completed(campaign, "stochastic", args.model, seed)
            if stochastic is None:
                raise FileNotFoundError(f"Run stochastic refinement for {args.model}, seed {seed} first")
            saved = None
        settings_path = stochastic / "metrics.json"
        settings = cp.read_json(settings_path)["S6"]["settings"]
        run_config = {**config, **source(model_path), "draws": DRAWS, "refinement": settings,
                      "settings_source": str(settings_path.relative_to(cp.ROOT)),
                      "settings_sha256": cp.file_hash(settings_path)}
        with cp.run(campaign, "distribution", args.model, seed, run_config) as path:
            data = data_for(config)
            test, n = data["sets"]["test"], config["n"]
            rows, draws = [], {}
            for pair in choose_pairs(config):
                k = pair["graph_pair_id"]
                A, B = repeat(test["A"][k], DRAWS), repeat(test["B"][k], DRAWS)
                valid = valid_permutations(test["A"][k], test["B"][k])
                generator = torch.Generator().manual_seed(10000 * seed + k)
                Q0 = sample_so(n, DRAWS, generator)
                mask = compatibility_mask(A[:1], B[:1])
                C = structural_cost(A[:1], B[:1], data["scale"])
                outputs, seconds = {}, {}

                def add(name, function):
                    start = time.perf_counter()
                    outputs[name] = function()
                    seconds[name] = time.perf_counter() - start

                add("random", lambda: random_permutations(DRAWS, n, generator))
                add("random_compatible", lambda: uniform_compatible_draws(mask[0], DRAWS, generator))
                add("hungarian_on_C", lambda: repeat(
                    project_to_permutation(C.max() - C).double()[0], DRAWS))
                add("randomized_assignment", lambda: compatible_projection(
                    torch.rand(DRAWS, n, n, generator=generator).double(), mask.expand(DRAWS, -1, -1)))
                state = {}

                def run_model():
                    state["Q"], P = sample(model, A, B, config, Q0=Q0)
                    return P.double()

                add("model", run_model)
                add("model_hard", lambda: compatible_projection(
                    state["Q"].abs(), mask.expand(DRAWS, -1, -1)))
                add("model_refined", lambda: project_to_permutation(
                    refine(state["Q"], A, B, settings, generator)))
                # These two reuse the model's endpoints, so add the model's own time.
                for name in ("model_hard", "model_refined"):
                    seconds[name] += seconds["model"]
                # The best possible sampler: shows how much TV comes from 1024 draws alone.
                add("exact_uniform", lambda: valid[torch.randint(len(valid), (DRAWS,),
                                                                 generator=generator)])
                for name, P in outputs.items():
                    result, _ = scores(P, valid)
                    rows.append({**pair, "seed": seed, "method": name, **result,
                                 "runtime": seconds[name] / DRAWS})
                    draws[f"{name}_pair{k}"] = P.argmax(dim=-1).numpy().astype(np.int8)
                print(k, pair["automorphisms"], {r["method"]: round(r["valid_rate"], 2)
                                                 for r in rows[-len(outputs):]}, flush=True)
            cp.write_csv(path / "sample_results.csv", rows)
            np.savez_compressed(path / "draws.npz", **draws)
            if saved is not None:
                with np.load(saved) as original:
                    different = sorted(key for key, values in draws.items()
                                       if key not in original or not np.array_equal(values, original[key]))
                    missing = sorted(set(original.files) - draws.keys())
                cp.write_json(path / "archive_comparison.json", {
                    "source": str(saved.relative_to(cp.ROOT)), "sha256": cp.file_hash(saved),
                    "compared_arrays": len(draws), "differing_arrays": different,
                    "missing_arrays": missing})
        if args.replay_archive:
            print(f"seed {seed} complete", flush=True)
    if args.replay_archive:
        print(campaign)


if __name__ == "__main__":
    main()
