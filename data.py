"""Synthetic graph isomorphism pairs: B = P A P^T."""

from itertools import permutations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class GraphPairDataset(Dataset):
    """Fixed-size Erdos-Renyi graphs, each paired with a randomly relabeled copy."""

    def __init__(self, num_samples, n, edge_probability, seed):
        generator = torch.Generator().manual_seed(seed)
        self.samples = [
            make_graph_pair(n, edge_probability, generator) for _ in range(num_samples)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def make_graph_pair(n, edge_probability, generator):
    # Draw each edge once, above the diagonal, then mirror it.
    upper = torch.triu(torch.rand(n, n, generator=generator) < edge_probability, diagonal=1)
    A = (upper | upper.T).float()
    # Shuffling the rows of I gives a uniformly random permutation matrix.
    P = torch.eye(n)[torch.randperm(n, generator=generator)]
    return {"A": A, "B": P @ A @ P.T, "P": P}  # each [n, n]


def make_dataloaders(config):
    """Train and test sets are drawn independently, using different seeds."""
    n, p, seed = config["n"], config["edge_probability"], config["seed"]
    train_set = GraphPairDataset(config["num_train"], n, p, seed)
    test_set = GraphPairDataset(config["num_test"], n, p, seed + 1)
    train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True)
    test_loader = DataLoader(test_set, batch_size=config["batch_size"])
    return train_loader, test_loader


def graph_codes(A, perms):
    """Integer code of the graph P A P^T for every permutation: [num_perms].

    Row p of perms has P[i, p[i]] = 1, so (P A P^T)[i, j] = A[p[i], p[j]].
    Two labeled graphs are equal exactly when their codes are equal.
    """
    rows, cols = np.triu_indices(A.shape[0], k=1)
    edges = A.numpy().astype(np.int64)[perms[:, rows], perms[:, cols]]
    return edges @ (1 << np.arange(len(rows), dtype=np.int64))


def all_permutations(n):
    """All n! permutations, identity first: [n!, n]. Practical for n <= 8."""
    return np.array(list(permutations(range(n))))


def canonical_code_and_automorphisms(A, perms):
    """A label-independent code of the graph, and |Aut(A)|."""
    codes = graph_codes(A, perms)
    return int(codes.max()), int((codes == codes[0]).sum())


def random_valid_rate(samples):
    """Exact chance that a uniform permutation is valid: mean of |Aut(A)| / n!."""
    perms = all_permutations(len(samples[0]["A"]))
    counts = [canonical_code_and_automorphisms(s["A"], perms)[1] for s in samples]
    return float(np.mean(counts) / len(perms))


def make_splits(config):
    """Train, validation, and test lists of samples.

    config["dataset"]: "general" (all graphs) or "unique" (trivial automorphisms).
    config["split"]:   "structure" keeps isomorphic graphs in a single split;
                       "pair" only keeps labeled pairs (A, B) in a single split.
    """
    n, seed = config["n"], config["seed_data"]
    generator = torch.Generator().manual_seed(seed)
    perms = all_permutations(n)
    sizes = {"train": config["num_train"], "val": config["num_val"], "test": config["num_test"]}
    splits = {name: [] for name in sizes}
    cache, owner = {}, {}  # labeled code -> (canonical code, |Aut|); key -> split

    for _ in range(1000 * sum(sizes.values())):
        open_splits = [name for name in sizes if len(splits[name]) < sizes[name]]
        if not open_splits:
            return splits["train"], splits["val"], splits["test"]
        sample = make_graph_pair(n, config["edge_probability"], generator)
        label_A = int(graph_codes(sample["A"], perms[:1])[0])
        label_B = int(graph_codes(sample["B"], perms[:1])[0])
        if label_A not in cache:
            cache[label_A] = canonical_code_and_automorphisms(sample["A"], perms)
        canonical, automorphisms = cache[label_A]
        if config["dataset"] == "unique" and automorphisms > 1:
            continue

        if config["split"] == "structure":
            # Every structure is assigned to one split at random: 70/10/20.
            key = canonical
            if key not in owner:
                u = np.random.default_rng([seed, key]).random()
                owner[key] = "train" if u < 0.7 else "val" if u < 0.8 else "test"
        else:
            key = (label_A, label_B)
            if key not in owner:
                owner[key] = open_splits[0]
        if owner[key] in open_splits:
            splits[owner[key]].append(sample)
    raise RuntimeError("Too few distinct graphs for the requested split sizes")


def stack(samples):
    """Stack a list of samples into one batch dictionary."""
    return {key: torch.stack([s[key] for s in samples]) for key in samples[0]}


def relabel(batch):
    """New random labels for every graph pair in a batch: same structures, new (A, B, P)."""
    n = batch["A"].shape[-1]
    S, P = (torch.eye(n)[torch.rand(len(batch["A"]), n).argsort(dim=1)] for _ in range(2))
    A = S @ batch["A"] @ S.transpose(-1, -2)
    return {"A": A, "B": P @ A @ P.transpose(-1, -2), "P": P}
