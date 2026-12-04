"""Turn the saved runs into summary.csv and two plots (plots need matplotlib)."""

import csv
import json
from collections import defaultdict

import numpy as np

from common import RESULTS

METRICS = ["flow_matching_loss", "valid_solution_rate", "exact_match_accuracy",
           "node_matching_accuracy", "graph_matching_error", "endpoint_error",
           "signed_permutation_distance", "max_orthogonality_error"]


def load_runs():
    runs = defaultdict(list)
    for path in sorted((RESULTS / "runs").glob("*.json")):
        runs[path.stem.rsplit("_seed", 1)[0]].append(json.loads(path.read_text()))
    return runs


def mean_std(values):
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def write_table(runs):
    rows = []
    for name, group in runs.items():
        row = {"run": name, "seeds": len(group), "parameters": group[0]["parameters"],
               "test_samples": group[0]["test"]["num_samples"],
               "train_valid": mean_std([g["train_eval"]["valid_solution_rate"] for g in group])[0],
               "train_fm": mean_std([g["train_eval"]["flow_matching_loss"] for g in group])[0],
               "val_valid": mean_std([g["val"]["valid_solution_rate"] for g in group])[0],
               "val_fm": mean_std([g["val"]["flow_matching_loss"] for g in group])[0]}
        for metric in METRICS:
            row[f"test_{metric}"], row[f"test_{metric}_std"] = mean_std(
                [g["test"][metric] for g in group])
        rows.append(row)
        print(f"{name:38s} {len(group)} params {row['parameters']:7d}"
              f" valid train {row['train_valid']:.3f} val {row['val_valid']:.3f}"
              f" test {row['test_valid_solution_rate']:.3f}+-{row['test_valid_solution_rate_std']:.3f}"
              f" FM test {row['test_flow_matching_loss']:.3f}"
              f" node {row['test_node_matching_accuracy']:.3f}"
              f" dist {row['test_signed_permutation_distance']:.2f}")
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def print_analysis(runs):
    for name, group in runs.items():
        if "analysis" not in group[0]:
            continue
        print(name)
        for key in ("correct", "shuffled", "zero"):
            c = [g["analysis"]["conditions"][key] for g in group]
            print("  condition", key, "valid %.3f FM %.3f" % tuple(
                np.mean([x[m] for x in c]) for m in ("valid_solution_rate", "flow_matching_loss")),
                  np.mean([x["loss_by_time_quarter"] for x in c], axis=0).round(3))
        for steps in ("10", "20", "50", "100"):
            print("  steps", steps, "valid %.3f" % np.mean(
                [g["analysis"]["integration"][steps]["valid_solution_rate"] for g in group]))
        rows = [r for g in group for r in g["analysis"]["coverage"]]
        print("  coverage %.3f, distinct %.2f of %.2f solutions, valid %.3f, graphs %d" % (
            *(np.mean([r[k] for r in rows])
              for k in ("coverage", "distinct_found", "solutions", "valid_rate")),
            len(rows) / len(group)))


def plots(runs):
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed; skipping plots")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b0b0b0", "xtick.color": "#666666",
                         "ytick.color": "#191919", "text.color": "#191919"})
    baselines = json.loads((RESULTS / "baselines.json").read_text())["n6"]
    labels = {"n6_hybrid_raw": "Model A (original inputs)",
              "n6_hybrid_structural": "+ structural cost C",
              "n6_hybrid_structural_and_residual": "+ C and residual D",
              "n6_both_losses": "+ C, D, extra losses",
              "n6_Q_state": "+ C, D, bracket head sees Q",
              "n6_wide": "+ C, D, double width",
              "n6_final_raw": "Wide, Q, 2x longer, original inputs",
              "n6_final_original_X": "Wide, 2x longer, + C, D",
              "n6_final": "Wide, Q, 2x longer, + C, D"}
    names = [name for name in labels if name in runs]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    values = [mean_std([g["test"]["valid_solution_rate"] for g in runs[n]]) for n in names]
    y = np.arange(len(names))[::-1]
    ax.barh(y, [100 * v[0] for v in values], xerr=[100 * v[1] for v in values], height=0.55,
            color="#257de0", ecolor="#666666", capsize=2)
    for yi, v in zip(y, values):
        ax.text(100 * (v[0] + v[1]) + 1, yi, f"{100 * v[0]:.1f}%", va="center", fontsize=9)
    hungarian = 100 * baselines["hungarian_on_C"]["valid_solution_rate"]
    random = 100 * baselines["random_exact"]
    ax.axvline(hungarian, color="#666666", linestyle="--", linewidth=1)
    ax.text(hungarian + 0.7, len(names) - 0.4, f"Hungarian on C, no learning: {hungarian:.0f}%",
            fontsize=8, color="#666666")
    ax.axvline(random, color="#666666", linewidth=1)
    ax.text(random + 0.7, len(names) - 0.4, f"random: {random:.1f}%", fontsize=8, color="#666666")
    ax.set_yticks(y, [labels[n] for n in names])
    ax.set_xlabel("Valid solutions on 512 test pairs, % (mean and std over 3 seeds)")
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(RESULTS / "valid_rate.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4))
    shown = [("n6_hybrid_raw", "#257de0"), ("n6_hybrid_structural_and_residual", "#f47230"),
             ("n6_final", "#00b894")]
    for name, color in shown:
        if name not in runs:
            continue
        history = runs[name][0]["history"]
        val = [(h["epoch"], h["val"]) for h in history if "val" in h]
        ax.plot(*zip(*val), color=color, linewidth=2, label=labels[name] + ", validation")
        train = np.array([h["flow_matching"] for h in history])
        block = train[: len(train) // 25 * 25].reshape(-1, 25).mean(axis=1)
        ax.plot(25 * np.arange(1, len(block) + 1), block, color=color, linewidth=1,
                linestyle=":", label=labels[name] + ", training")
    ax.axhline(baselines["zero_generator"]["flow_matching_loss"], color="#666666", linewidth=1)
    ax.text(0, baselines["zero_generator"]["flow_matching_loss"] + 0.008,
            "always predict zero", fontsize=8, color="#666666")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Flow matching loss")
    ax.set_ylim(0, 0.65)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "loss_curves.png", dpi=150)


if __name__ == "__main__":
    if (RESULTS / "summary.csv").exists():
        raise SystemExit("summary.csv already exists and must not be overwritten")
    all_runs = load_runs()
    write_table(all_runs)
    print_analysis(all_runs)
    plots(all_runs)
