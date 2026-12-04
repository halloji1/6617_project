"""Helpers for the inference-only experiments."""

import numpy as np
import torch

import campaign as cp
import metrics
from data import all_permutations, graph_codes
from features import compatibility_mask, structural_cost
from train_research import DATA_KEYS, data_for, load_model, structure_codes


def trained(experiment, name, seeds=(0, 1, 2), campaign=None):
    """Yield (seed, model, config, run path) for every finished run."""
    campaign = campaign or cp.current_campaign()
    for seed in seeds:
        path = cp.completed(campaign, experiment, name, seed)
        if path is not None:
            model, config = load_model(path)
            yield seed, model, config, path


def source(path):
    """Which checkpoint an inference-only run used."""
    return {"source_checkpoint": str(path.relative_to(cp.ROOT)) + "/checkpoint_best.pt",
            "source_checkpoint_sha256": cp.file_hash(path / "checkpoint_best.pt")}


def pair_info(config, split):
    """Per pair: structure id, |Aut|, and number of compatible permutations."""
    key = tuple((k, config[k]) for k in DATA_KEYS)
    eval_set = data_for(config)["sets"][split]
    codes = structure_codes(key, split)[: len(eval_set["A"])]
    perms = torch.from_numpy(all_permutations(config["n"]))
    masks = compatibility_mask(eval_set["A"], eval_set["B"])
    rows = []
    for k, (code, automorphisms) in enumerate(codes):
        inside = masks[k][torch.arange(config["n"]), perms].all(dim=1)
        rows.append({"graph_pair_id": k, "graph_structure_id": code,
                     "automorphisms": automorphisms, "compatible": int(inside.sum()),
                     "edges": int(eval_set["A"][k].sum() / 2)})
    return rows


def matching_inputs(config, split):
    data = data_for(config)
    s = data["sets"][split]
    # Scale C by its mean per pair, so that gamma means the same for every pair.
    C = structural_cost(s["A"], s["B"], data["scale"])
    C = C / C.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    return s, C, compatibility_mask(s["A"], s["B"])


def sample_rows(info, Q, P_pred, eval_set, seed, seconds=0.0, sample_id=0, **extra):
    """One CSV row per graph pair. Q may be None for methods without a continuous state."""
    state = P_pred.double() if Q is None else Q
    values = metrics.per_sample(state, P_pred, eval_set["A"], eval_set["B"], eval_set["P"])
    columns = P_pred.argmax(dim=-1)
    rows = []
    for k, pair in enumerate(info):
        row = {**pair, "seed": seed, "sample_id": sample_id, **extra,
               **{name: v[k].item() for name, v in values.items()},
               "permutation": " ".join(str(c) for c in columns[k].tolist()),
               "runtime": seconds / len(info)}
        if Q is None:
            row["signed_permutation_distance"] = row["orthogonality_error"] = ""
        rows.append(row)
    return rows


def valid_permutations(A, B):
    """All valid permutation matrices of one pair: [count, n, n]."""
    perms = all_permutations(len(A))
    codes = graph_codes(A, perms)
    target = graph_codes(B, perms[:1])[0]
    return torch.eye(len(A), dtype=torch.float64)[torch.from_numpy(perms[codes == target])]


def structure_bootstrap(values, structures, draws=4000, seed=0):
    """95% interval of the mean, resampling whole graph structures (not pairs)."""
    values, structures = np.asarray(values, float), np.asarray(structures)
    names, index = np.unique(structures, return_inverse=True)
    sums = np.bincount(index, values)
    counts = np.bincount(index)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(names), (draws, len(names)))
    pair_level = sums[picks].sum(1) / counts[picks].sum(1)
    structure_level = (sums / counts)[picks].mean(1)
    q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    return {"pair_mean": float(values.mean()), "pair_ci": q(pair_level),
            "structure_mean": float((sums / counts).mean()), "structure_ci": q(structure_level),
            "structures": len(names), "pairs": len(values)}
