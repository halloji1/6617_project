"""Replay the main table and compare initializers with frozen six-node checkpoints."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from time import perf_counter

import numpy as np
import torch

import campaign as cp
import metrics
from energy import energies, refine
from evaluation import pair_info, sample_rows, source, structure_bootstrap, valid_permutations
from features import compatibility_mask, structural_cost
from geometry import (compatible_projection, project_to_permutation, random_skew, sample_so,
                      to_signed_permutation)
from integrators import cayley_step, exponential_step
from pipeline import integrate_flow
from stochastic import nearest_valid_distance
from train_research import data_for, load_model

DESCENT = {"refine_steps": 200, "refine_step_size": 1.0, "beta": 0.1}
ORIGINAL = {
    "hybrid_c": ("signed_targets", "T1_C_fixed"),
    "hybrid_cd": ("signed_targets", "T2_CD_fixed"),
    "direct_cd": ("expressivity", "E1_direct_fixed"),
    "q_hybrid_cd": ("reference", "old_n6_final_Q"),
}
RESPLIT = {
    "hybrid_c": ("new_split", "T1_C_fixed"),
    "direct_c": ("new_split", "direct_C_fixed"),
}


def normalized_cost(A, B, scale):
    C = structural_cost(A, B, scale)
    return C / C.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


def polar_start(C, bandwidth):
    """Project an entrywise feature similarity matrix onto SO(n)."""
    U, _, Vh = torch.linalg.svd((-C.double() / bandwidth).exp())
    U[:, :, -1] *= torch.linalg.det(U @ Vh).sign()[:, None]
    return U @ Vh


def masked_exact(A, B, mask):
    """Find the first exact isomorphism among feature-compatible assignments.

    The search visits the rows with the fewest compatible columns first. It counts
    complete assignments checked against the adjacency matrix before the first hit.
    """
    outputs, counts = [], []
    for a, b, allowed in zip(A.numpy(), B.numpy(), mask.numpy()):
        n = len(a)
        columns = [np.flatnonzero(row).tolist() for row in allowed]
        order = sorted(range(n), key=lambda row: len(columns[row]))
        permutation = np.empty(n, dtype=np.int64)
        examined = 0

        def search(depth, used):
            nonlocal examined
            if depth == n:
                examined += 1
                return np.array_equal(a[permutation[:, None], permutation], b)
            row = order[depth]
            for col in columns[row]:
                bit = 1 << col
                if not used & bit:
                    permutation[row] = col
                    if search(depth + 1, used | bit):
                        return True
            return False

        if not search(0, 0):
            raise ValueError("No exact isomorphism in the feature compatibility mask")
        outputs.append(permutation)
        counts.append(examined)
    return torch.eye(A.shape[-1], dtype=torch.float64)[np.stack(outputs)], counts


@dataclass
class Measurement:
    start: torch.Tensor | None
    endpoint: torch.Tensor | None
    permutation: torch.Tensor
    checked: list[int] | None
    seconds: float
    refinement_seconds: float


def measure(start, decode, batch, repeats, settings=None, step=exponential_step, noise_seed=None):
    """Time start, refinement and decoding on CPU. The first execution warms up."""
    A, B = batch["A"], batch["B"]
    elapsed, refinement = [], []
    for _ in range(repeats + 1):
        before = perf_counter()
        Q0 = start()
        after_start = perf_counter()
        if settings is None:
            Q = Q0
        else:
            generator = None if noise_seed is None else torch.Generator().manual_seed(noise_seed)
            Q = refine(Q0, A, B, settings, generator=generator, step=step)
        after_refinement = perf_counter()
        P, checked = decode(Q)
        elapsed.append(perf_counter() - before)
        refinement.append(after_refinement - after_start)
    return Measurement(Q0, Q, P, checked, median(elapsed[1:]), median(refinement[1:]))


def plain_decode(Q):
    return project_to_permutation(Q), None


def fit_classical(scale, val, kind):
    """Select a perturbation scale or SVD bandwidth on validation only."""
    grid = (0.25, 0.5, 1.0, 2.0, 4.0)
    trials = {}
    for value in grid:
        Q0 = classical_start(val, scale, 91, kind, value)()
        Q = refine(Q0, val["A"], val["B"], DESCENT)
        P, _ = plain_decode(Q)
        trials[str(value)] = metrics.valid_solution_rate(val["A"].double(), val["B"].double(), P)
    return float(max(trials, key=trials.get)), trials


def classical_start(batch, scale, seed, kind, value):
    A, B = batch["A"], batch["B"]
    if kind == "polar":
        return lambda: polar_start(normalized_cost(A, B, scale), value)

    def from_hungarian():
        C = normalized_cost(A, B, scale)
        Q = to_signed_permutation(project_to_permutation(C.amax() - C))
        if value == 0:
            return Q
        generator = torch.Generator().manual_seed(seed)
        noise = random_skew(len(A), A.shape[-1], generator)
        noise /= torch.linalg.matrix_norm(noise).clamp_min(1e-12)[:, None, None]
        return exponential_step(Q, noise, value)

    return from_hungarian


def model_start(models, name, batch, haar_start, step=exponential_step):
    model, config = models[name]
    return lambda: integrate_flow(model, batch["A"], batch["B"], config, haar_start(), step)


def collect(measurement, setting, name, budget, batch, info, seed, valid_sets):
    count = 0 if setting is None else setting["refine_steps"]
    rows = sample_rows(info, measurement.endpoint, measurement.permutation, batch, seed,
                       measurement.seconds, method=name, budget=budget, refine_steps=count)
    Q0, Q = measurement.start, measurement.endpoint
    if Q0 is not None:
        A, B = batch["A"].to(Q), batch["B"].to(Q)
        initial_graph, initial_perm = energies(Q0, A, B)
        graph, perm = energies(Q, A, B)
        distances = nearest_valid_distance(Q, batch, valid_sets=valid_sets)
        for i, row in enumerate(rows):
            row.update(initial_graph_energy=initial_graph[i].item(),
                       initial_permutation_energy=initial_perm[i].item(),
                       graph_energy=graph[i].item(), permutation_energy=perm[i].item(),
                       distance_to_valid_so=distances[i].item())
    if measurement.checked is not None:
        for row, checked in zip(rows, measurement.checked):
            row["candidates_checked"] = checked
    return rows


def references(split, seed):
    refs = dict(ORIGINAL if split == "original" else RESPLIT)
    if split == "original" and seed == 0:
        refs["longer_hybrid_c"] = ("longer", "T1_C_fixed_6000")
    return {method: cp.archived_run(*ref, seed) for method, ref in refs.items()}


def run_seed(path, split, seed, repeats, refs):
    models = {name: load_model(ref) for name, ref in refs.items()}
    config = models["hybrid_c"][1]
    data = data_for(config)
    test, val = (data["sets"][name] for name in ("test", "val"))
    scale = data["scale"]
    A, B = test["A"], test["B"]
    info = pair_info(config, "test")
    valid_sets = [valid_permutations(a, b) for a, b in zip(A, B)]
    cp.extend_metadata(path, data_hashes={name: cp.data_hash(data["samples"][name])
                                        for name in ("train", "val", "test")},
                       test_pairs=len(info), test_structures=len({r["graph_structure_id"] for r in info}))
    classical = {kind: fit_classical(scale, val, kind)
                 for kind in ("perturbed_hungarian", "polar")}
    rows, timings, calibration = [], [], {}

    def save(name, budget, measurement, setting=None):
        rows.extend(collect(measurement, setting, name, budget, test, info, seed, valid_sets))
        timings.append({"method": name, "budget": budget,
                        "batch_seconds": measurement.seconds,
                        "refinement_seconds": measurement.refinement_seconds,
                        "pairs": len(A), "refine_steps": 0 if setting is None else setting["refine_steps"]})
        print(name, budget, "valid", np.mean([r["valid_solution"] for r in rows[-len(A):]]),
              "seconds", measurement.seconds)

    def hungarian(_):
        C = normalized_cost(A, B, scale)
        return project_to_permutation(C.amax() - C), None

    save("hungarian", "baseline", measure(lambda: None, hungarian, test, repeats))
    save("masked_exact", "baseline", measure(lambda: None, lambda _: masked_exact(
        A, B, compatibility_mask(A, B)), test, repeats))

    def starts_for(batch, perturbation_seed, haar_seed):
        def haar_start():
            return sample_so(A.shape[-1], len(batch["A"]),
                             torch.Generator().manual_seed(haar_seed))

        torch.testing.assert_close(haar_start(), batch["Q0"], atol=0, rtol=0)
        return {"haar": haar_start,
                **{name: model_start(models, name, batch, haar_start) for name in models},
                **{kind: classical_start(batch, scale, perturbation_seed, kind, selection[0])
                   for kind, selection in classical.items()}}

    test_starts = starts_for(test, 200 + seed, 2)
    val_starts = starts_for(val, 91, 1)
    for name, start in test_starts.items():
        save(name, "unrefined", measure(start, plain_decode, test, repeats))
        save(name, "equal_steps", measure(start, plain_decode, test, repeats, DESCENT), DESCENT)

    def mask_decode(Q):
        return compatible_projection(Q.abs(), compatibility_mask(A, B)), None

    masked = measure(test_starts["hybrid_c"], mask_decode, test, repeats)
    save("hybrid_c_masked", "unrefined", masked)
    # Masked recovery can choose a different permutation. Use the same geometric
    # distance definition as for every other continuous endpoint.
    nearest = project_to_permutation(masked.endpoint)
    distance = metrics.signed_permutation_distance(masked.endpoint, nearest)
    for row, value in zip(rows[-len(A):], distance):
        row["signed_permutation_distance"] = value.item()
    exact_start = classical_start(test, scale, 0, "perturbed_hungarian", 0)
    save("hungarian_without_perturbation", "equal_steps", measure(
        exact_start, plain_decode, test, repeats, DESCENT), DESCENT)

    # Estimate a same-latency step budget using validation timings only. The
    # estimate is linear in the number of refinement steps and capped at 400.
    # Actual test timings are saved so a reader can check how closely they match.
    matched = ["haar", *classical, *(name for name in models if name.startswith("direct"))]
    targets = {name: measure(val_starts[name], plain_decode, val, repeats, DESCENT).seconds
               for name in ("hybrid_c", "hybrid_cd") if name in models}
    for name in matched:
        control = measure(val_starts[name], plain_decode, val, repeats, DESCENT)
        cost_per_step = control.refinement_seconds / DESCENT["refine_steps"]
        fixed_cost = control.seconds - control.refinement_seconds
        target = "hybrid_cd" if name == "direct_cd" else "hybrid_c"
        step_count = min(400, max(0, int((targets[target] - fixed_cost) / cost_per_step)))
        calibration[name] = {"reference": target, "target_batch_seconds": targets[target],
                             "fixed_seconds": fixed_cost, "seconds_per_step": cost_per_step,
                             "chosen_steps": step_count}
        settings = {**DESCENT, "refine_steps": step_count}
        save(name, "matched_latency", measure(
            test_starts[name], plain_decode, test, repeats, settings), settings)

    cayley_start = model_start(models, "hybrid_c", test, test_starts["haar"], cayley_step)
    save("hybrid_c_cayley", "equal_steps", measure(
        cayley_start, plain_decode, test, repeats, DESCENT, cayley_step), DESCENT)
    if split == "original":
        saved_metrics = cp.archived_run("stochastic", "T1_C_fixed", seed) / "metrics.json"
        model_noisy = cp.read_json(saved_metrics)
        replay = {}
        for name, label in (("haar", "S3"), ("hybrid_c", "S6")):
            setting = model_noisy[label]["settings"]
            save(name, "archived_langevin", measure(
                test_starts[name], plain_decode, test, repeats, setting,
                noise_seed=100 + seed), setting)
        for name, budget, label in (
            ("haar", "unrefined", "S1"), ("haar", "equal_steps", "S2"),
            ("haar", "archived_langevin", "S3"), ("hybrid_c", "unrefined", "S4"),
            ("hybrid_c", "equal_steps", "S5"), ("hybrid_c", "archived_langevin", "S6"),
        ):
            valid = np.mean([r["valid_solution"] for r in rows
                             if r["method"] == name and r["budget"] == budget])
            replay[label] = {"valid": valid, "archived_valid": model_noisy[label]["valid"],
                             "settings": model_noisy[label]["settings"]}
            print("archive replay", label, replay[label])
        cp.write_json(path / "archive_replay.json", {
            "source": str(saved_metrics.relative_to(cp.ROOT)),
            "sha256": cp.file_hash(saved_metrics), "noise_seed": 100 + seed, "groups": replay})

    cp.write_csv(path / "sample_results.csv", rows)
    cp.write_csv(path / "timing.csv", timings)
    cp.write_json(path / "validation.json", {"classical": classical, "latency": calibration})
    return rows, timings


def summarize(rows, timings, run_paths):
    grouped = defaultdict(dict)
    for r in rows:
        grouped[r["method"], r["budget"]][r["seed"], r["graph_pair_id"]] = r
    summary, paired = [], []
    hungarian = grouped["hungarian", "baseline"]
    ref = grouped["hybrid_c", "equal_steps"]
    for (method, budget), group in grouped.items():
        entries = list(group.values())
        picked = [r["valid_solution"] for r in entries]
        seconds = [r["batch_seconds"] for r in timings
                   if r["method"] == method and r["budget"] == budget]
        interval = structure_bootstrap(picked, [r["graph_structure_id"] for r in entries])
        failed = [r["valid_solution"] for key, r in group.items()
                  if not hungarian[key]["valid_solution"]]
        result = {"method": method, "budget": budget, **interval,
                  "seeds": len({r["seed"] for r in entries}),
                  "unique_pairs": len({r["graph_pair_id"] for r in entries}),
                  "valid_on_hungarian_failures": np.mean(failed) if failed else "",
                  "median_batch_seconds": median(seconds),
                  "max_orthogonality_error": max((r["orthogonality_error"] for r in entries
                                                 if r["orthogonality_error"] != ""), default="")}
        for key in ("initial_graph_energy", "initial_permutation_energy", "graph_energy",
                    "permutation_energy", "signed_permutation_distance", "candidates_checked"):
            values = [r[key] for r in entries if r.get(key, "") != ""]
            result[key] = np.mean(values) if values else ""
        distances = [r["distance_to_valid_so"] for r in entries if "distance_to_valid_so" in r]
        result["within_valid_0.25"] = np.mean(np.asarray(distances) <= 0.25) if distances else ""
        summary.append(result)
        if (method, budget) != ("hybrid_c", "equal_steps"):
            # For CD-only ablations use the same features on both sides.
            compare_cd = (method == "direct_cd" and budget in ("equal_steps", "matched_latency")
                          or method == "q_hybrid_cd" and budget == "equal_steps")
            reference = grouped["hybrid_cd", "equal_steps"] if compare_cd else ref
            keys = sorted(reference.keys() & group.keys())
            differences = [reference[key]["valid_solution"] - group[key]["valid_solution"]
                           for key in keys]
            paired.append({"reference": reference[keys[0]]["method"], "method": method,
                           "budget": budget, **structure_bootstrap(
                               differences, [group[key]["graph_structure_id"] for key in keys])})
    return {"runs": run_paths, "methods": summary, "paired": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("original", "resplit"), nargs="+",
                        default=("original", "resplit"))
    parser.add_argument("--seeds", type=int, choices=(0, 1, 2), nargs="+", default=(0, 1, 2))
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    if args.timing_repeats < 1:
        parser.error("--timing-repeats must be positive")
    torch.set_num_threads(1)
    campaign = cp.new_campaign(cp.FOLLOW_UP)
    print(f"Writing to {campaign.relative_to(cp.ROOT)}", flush=True)
    for split in dict.fromkeys(args.split):
        rows, times, paths = [], [], []
        for seed in dict.fromkeys(args.seeds):
            refs = references(split, seed)
            model_config = cp.read_json(refs["hybrid_c"] / "config.json")
            config = {"seed": seed, "split": split, "seed_data": model_config["seed_data"],
                      "refinement": DESCENT,
                      "timing_repeats": args.timing_repeats,
                      "checkpoints": {method: source(ref) for method, ref in refs.items()}}
            with cp.run(campaign, "final_controls", split, seed, config) as path:
                measures, timings = run_seed(path, split, seed, args.timing_repeats, refs)
                rows.extend(measures)
                times.extend(timings)
                paths.append(str(path.relative_to(campaign)))
            print(f"{split} seed {seed} complete", flush=True)
        summary = summarize(rows, times, paths)
        cp.write_json(campaign / f"{split}_summary.json", summary)
        cp.write_csv(campaign / f"{split}_summary.csv", summary["methods"])
        cp.write_csv(campaign / f"{split}_paired.csv", summary["paired"])
    print(campaign)


if __name__ == "__main__":
    main()
