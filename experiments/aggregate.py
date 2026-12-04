"""Build summary.csv, tables.json and all plots from finished runs.

Writes only inside the current campaign. Plots need matplotlib (optional).
"""

import csv
import json
from collections import defaultdict

import numpy as np

import campaign as cp
from evaluation import structure_bootstrap


def runs(experiment):
    """{name: {seed: newest finished run path}}"""
    found = defaultdict(dict)
    root = cp.current_campaign() / experiment
    for status in sorted(root.glob("*/seed_*/*/status.json")):
        if cp.read_json(status)["status"] == "completed":
            name, seed = status.parts[-4], int(status.parts[-3].split("_")[1])
            found[name][seed] = status.parent
    return found


def rows_of(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def spread(values):
    values = [float(v) for v in values]
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def training_tables(summary):
    table = {}
    for experiment in ("reference", "signed_targets", "expressivity", "longer", "new_split"):
        for name, by_seed in runs(experiment).items():
            results = {s: cp.read_json(p / "metrics.json") for s, p in by_seed.items()}
            first_result = next(iter(results.values()))
            if "valid_solution_rate" not in first_result.get("val", {}):
                continue  # bound checks live here too; they are not training runs
            first = next(iter(by_seed.values()))
            config, meta = cp.read_json(first / "config.json"), cp.read_json(first / "metadata.json")
            row = {"parameters": meta["parameters"], "seeds": len(results), "config": config}
            for split in ("train", "val", "test"):
                for metric in ("valid_solution_rate", "flow_matching_loss", "node_matching_accuracy",
                               "exact_match_accuracy", "signed_permutation_distance"):
                    values = [r[split][metric] for r in results.values()]
                    row[f"{split}_{metric}"], row[f"{split}_{metric}_std"] = spread(values)
                row[f"{split}_relative_loss"] = spread(
                    [r[split]["flow_matching_loss"] / r[split]["zero_generator_loss"]
                     for r in results.values()])[0]
            row["seed_valid_test"] = {s: r["test"]["valid_solution_rate"] for s, r in results.items()}
            row["seconds"] = spread([cp.read_json(p / "status.json")["seconds"]
                                     for p in by_seed.values()])[0]
            table[f"{experiment}/{name}"] = row
            summary.append(summary_row(experiment, name, config, meta, by_seed,
                                       valid_solution_rate=row["test_valid_solution_rate"],
                                       valid_solution_rate_std=row["test_valid_solution_rate_std"],
                                       flow_matching_loss=row["test_flow_matching_loss"],
                                       signed_permutation_distance=row["test_signed_permutation_distance"],
                                       orthogonality_error=max(r["test"]["max_orthogonality_error"]
                                                               for r in results.values()),
                                       projection_method="hungarian", runtime=row["seconds"]))
    return table


def summary_row(experiment, name, config, meta, by_seed, **values):
    structures = meta.get("structures", {})
    return {
        "campaign_id": cp.current_campaign().name, "experiment_id": f"{experiment}/{name}",
        "run_id": ";".join(p.name for p in by_seed.values()),
        "model_type": config.get("model_type", ""), "parameter_count": meta.get("parameters", ""),
        "graph_size": config.get("n", ""), "conditioning": config.get("conditioning", ""),
        "state_representation": config.get("symmetric_state", ""),
        "target_strategy": config.get("target_strategy", ""),
        "projection_method": "", "spectrum_type": config.get("spectrum", ""),
        "integration_method": "exponential", "integration_steps": config.get("integration_steps", ""),
        "refinement_method": "none", "temperature": "", "training_epochs": config.get("epochs", ""),
        "seed_count": len(by_seed), "test_samples": config.get("num_test", ""),
        "graph_structure_count": structures.get("test", ""),
        "valid_solution_rate": "", "valid_solution_rate_std": "", "flow_matching_loss": "",
        "signed_permutation_distance": "", "solution_coverage": "",
        "total_variation_distance": "", "orthogonality_error": "", "runtime": "", **values}


def projection_tables(summary):
    table = {}
    for name, by_seed in runs("projection").items():
        per_split = {}
        for split in ("train", "val", "test"):
            groups = defaultdict(list)
            for seed, path in by_seed.items():
                for row in rows_of(path / f"sample_results_{split}.csv"):
                    groups[row["method"]].append(row)
            # Which pairs does Hungarian on C fail? (It is deterministic.)
            data = "1" if name.startswith("new_split") or name.endswith("data1") else "0"
            base = runs("projection")[f"baselines_data{data}"]
            p1 = {r["graph_pair_id"]: int(r["valid_solution"])
                  for r in rows_of(base[0] / f"sample_results_{split}.csv")
                  if r["method"] == "P1_hungarian_on_C"}
            per_split[split] = {}
            for method, rows in groups.items():
                valid = np.array([int(r["valid_solution"]) for r in rows])
                structure = [r["graph_structure_id"] for r in rows]
                ambiguous = np.array([int(r["compatible"]) > int(r["automorphisms"]) for r in rows])
                failed = np.array([p1[r["graph_pair_id"]] == 0 for r in rows])
                by_s = defaultdict(list)
                for r, v in zip(rows, valid):
                    by_s[r["seed"]].append(v)
                seed_means = [np.mean(v) for v in by_s.values()]
                exact = np.array([int(r["automorphisms"]) / int(r["compatible"]) for r in rows])
                # For the uncertainty of one test set, average the seeds for each pair.
                per_split[split][method] = {
                    "valid_mean": spread(seed_means)[0], "valid_seed_std": spread(seed_means)[1],
                    "p1_failed": float(valid[failed].mean()), "p1_solved": float(valid[~failed].mean()),
                    "ambiguous": float(valid[ambiguous].mean()),
                    "ambiguous_pairs": int(ambiguous.sum() / len(by_s)),
                    "p1_failed_pairs": int(failed.sum() / len(by_s)),
                    "uniform_compatible_exact": float(exact.mean()),
                    "uniform_compatible_exact_ambiguous": float(exact[ambiguous].mean()),
                    "bootstrap": structure_bootstrap(valid, structure),
                    "mean_compatible": float(np.mean([int(r["compatible"]) for r in rows])),
                    "seconds_per_pair": float(np.mean([float(r["runtime"]) for r in rows]))}
                if split == "test":
                    path = by_seed[min(by_seed)]
                    config = cp.read_json(path / "config.json")
                    meta = cp.read_json(path / "metadata.json")
                    values = per_split[split][method]
                    summary.append(summary_row(
                        "projection", f"{name}/{method}", config, meta, by_seed,
                        valid_solution_rate=values["valid_mean"],
                        valid_solution_rate_std=values["valid_seed_std"],
                        graph_structure_count=values["bootstrap"]["structures"],
                        projection_method=method, runtime=values["seconds_per_pair"]))
        gammas = [cp.read_json(p / "metrics.json")["gamma"] for p in by_seed.values()
                  if (p / "metrics.json").exists()]
        table[name] = {"gammas": gammas, **per_split}
    return table


def generalization_table():
    """Where does the plain model fail? Split test pairs by simple graph properties."""
    table = {}
    for name, by_seed in runs("projection").items():
        if name.startswith("baselines") or name.startswith("new_split"):
            continue
        rows = []
        for path in by_seed.values():
            for split in ("train", "val", "test"):
                rows += [{**r, "split": split} for r in rows_of(path / f"sample_results_{split}.csv")
                         if r["method"] == "P4_plain"]
        def rate(keep):
            chosen = [int(r["valid_solution"]) for r in rows if keep(r)]
            return [float(np.mean(chosen)) if chosen else None, len(chosen) // len(by_seed)]
        out = {}
        for split in ("train", "val", "test"):
            inside = lambda r, s=split: r["split"] == s
            out[split] = {
                "structures": len({r["graph_structure_id"] for r in rows if inside(r)}),
                "by_automorphisms": {label: rate(lambda r, lo=lo, hi=hi, s=split: r["split"] == s
                                                  and lo <= int(r["automorphisms"]) <= hi)
                                     for label, lo, hi in (("1-2", 1, 2), ("3-8", 3, 8), ("9+", 9, 999))},
                "by_compatible": {label: rate(lambda r, lo=lo, hi=hi, s=split: r["split"] == s
                                               and lo <= int(r["compatible"]) <= hi)
                                  for label, lo, hi in (("1-2", 1, 2), ("3-8", 3, 8), ("9+", 9, 999))},
                "by_edges": {label: rate(lambda r, lo=lo, hi=hi, s=split: r["split"] == s
                                          and lo <= int(r["edges"]) <= hi)
                             for label, lo, hi in (("0-5", 0, 5), ("6-9", 6, 9), ("10-15", 10, 15))},
                "mean_automorphisms": float(np.mean([int(r["automorphisms"]) for r in rows if inside(r)])),
                "bootstrap": structure_bootstrap(
                    [int(r["valid_solution"]) for r in rows if inside(r)],
                    [r["graph_structure_id"] for r in rows if inside(r)])}
        # Copies of the largest structures: is a split dominated by a few of them?
        for split in ("train", "val", "test"):
            counts = defaultdict(int)
            for r in rows:
                if r["split"] == split:
                    counts[r["graph_structure_id"]] += 1
            top = sorted(counts.values(), reverse=True)[:5]
            out[split]["share_of_top5_structures"] = sum(top) / sum(counts.values())
        table[name] = out
    return table


def average_runs(experiment, name_filter, file):
    """Mean over seeds of nested JSON results for runs whose name passes the filter."""
    out = {}
    for name, by_seed in runs(experiment).items():
        if name_filter(name):
            out[name] = [cp.read_json(p / file) for p in by_seed.values()]
    return out


def distribution_table(summary):
    table = {}
    for name, by_seed in runs("distribution").items():
        groups = defaultdict(lambda: defaultdict(list))
        for seed, path in by_seed.items():
            for row in rows_of(path / "sample_results.csv"):
                groups[row["method"]][seed].append(row)
        table[name] = {}
        for method, by in groups.items():
            means = {}
            for key in ("valid_rate", "coverage", "tv", "tv_valid_only", "distinct_valid", "solutions",
                        "best_of_1", "best_of_4", "best_of_16", "best_of_64",
                        "coverage_of_1", "coverage_of_4", "coverage_of_16", "coverage_of_64", "runtime"):
                per_seed = [np.nanmean([float(r[key]) for r in rows]) for rows in by.values()]
                means[key], means[key + "_std"] = spread(per_seed)
            means["pairs"] = len(next(iter(by.values())))
            table[name][method] = means
            path = by_seed[min(by_seed)]
            summary.append(summary_row(
                "distribution", f"{name}/{method}", cp.read_json(path / "config.json"),
                cp.read_json(path / "metadata.json"), by_seed,
                valid_solution_rate=means["valid_rate"], valid_solution_rate_std=means["valid_rate_std"],
                solution_coverage=means["coverage"], total_variation_distance=means["tv"],
                test_samples=means["pairs"], graph_structure_count=means["pairs"],
                refinement_method="langevin" if method == "model_refined" else "none",
                projection_method=method, runtime=means["runtime"]))
    return table


def stochastic_table(summary):
    table = {}
    for name, by_seed in runs("stochastic").items():
        if name in ("mixing_check", "fairness_random_400_steps"):
            continue  # these have their own tables
        results = [cp.read_json(p / "metrics.json") for p in by_seed.values()]
        table[name] = {}
        for group in results[0]:
            row = {"settings": [r[group]["settings"] for r in results]}
            for key in ("valid", "distance_mean", "graph_energy", "perm_energy", "orthogonality_max",
                        "seconds"):
                row[key], row[key + "_std"] = spread([r[group][key] for r in results])
            for key in ("concentration", "valid_concentration"):
                row[key] = {e: spread([r[group][key][e] for r in results])[0]
                            for e in results[0][group][key]}
            table[name][group] = row
            path = by_seed[min(by_seed)]
            T = [s.get("temperature", 0) for s in row["settings"]]
            summary.append(summary_row(
                "stochastic", f"{name}/{group}", cp.read_json(path / "config.json"),
                cp.read_json(path / "metadata.json"), by_seed, valid_solution_rate=row["valid"],
                valid_solution_rate_std=row["valid_std"],
                signed_permutation_distance=row["distance_mean"],
                orthogonality_error=row["orthogonality_max"],
                refinement_method=results[0][group]["refinement"],
                temperature=";".join(str(t) for t in T), runtime=row["seconds"]))
    return table


def integration_table(summary):
    table = {}
    for name, by_seed in runs("integration").items():
        if name == "scaling":
            continue
        results = [cp.read_json(p / "metrics.json") for p in by_seed.values()]
        table[name] = {"reference_gap": {k: spread([r[k] for r in results])[0] for k in
                                         ("reference_gap_mean", "reference_gap_median",
                                          "reference_gap_95")}, "rows": []}
        for k, first in enumerate(results[0]["rows"]):
            row = {"method": first["method"], "steps": first["steps"]}
            for key in ("seconds", "valid", "error_mean", "error_median", "orthogonality_mean",
                        "orthogonality_max", "distance"):
                row[key], row[key + "_std"] = spread([r["rows"][k][key] for r in results])
            table[name]["rows"].append(row)
            path = by_seed[min(by_seed)]
            summary.append(summary_row(
                "integration", f"{name}/{row['method']}_{row['steps']}",
                cp.read_json(path / "config.json"), cp.read_json(path / "metadata.json"), by_seed,
                valid_solution_rate=row["valid"], valid_solution_rate_std=row["valid_std"],
                signed_permutation_distance=row["distance"],
                orthogonality_error=row["orthogonality_max"], integration_method=row["method"],
                integration_steps=row["steps"], runtime=row["seconds"]))
    return table


def main():
    campaign = cp.current_campaign()
    summary, tables = [], {}
    tables["training"] = training_tables(summary)
    tables["projection"] = projection_tables(summary)
    tables["generalization"] = generalization_table()
    tables["bound"] = average_runs("expressivity", lambda n: n.startswith("bound_"), "metrics.json")
    tables["stochastic"] = stochastic_table(summary)
    tables["integration"] = integration_table(summary)
    tables["distribution"] = distribution_table(summary)
    paths = runs("signed_targets").get("path_lengths")
    if paths:
        tables["path_lengths"] = cp.read_json(paths[0] / "metrics.json")
    fairness = runs("stochastic").get("fairness_random_400_steps")
    if fairness:
        tables["fairness"] = {s: cp.read_json(p / "metrics.json") for s, p in fairness.items()}
    mixing = runs("stochastic").get("mixing_check")
    if mixing:
        tables["mixing"] = rows_of(mixing[0] / "mixing.csv")
    scaling = runs("integration").get("scaling")
    if scaling:
        tables["scaling"] = rows_of(scaling[0] / "scaling.csv")
    cp.write_csv(campaign / "summary.csv", summary)
    cp.write_json(campaign / "tables.json", tables)
    try:
        from plots import make_plots
        make_plots(campaign, tables)
    except Exception as error:  # a plot problem must never lose results
        print("plots failed:", repr(error))


if __name__ == "__main__":
    main()
