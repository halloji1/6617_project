"""All campaign plots, as PNG and PDF. Needs matplotlib (optional)."""

import csv
import json
from collections import defaultdict

import numpy as np

import campaign as cp

BLUE, ORANGE, AQUA, YELLOW, PINK = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
COLORS = (BLUE, ORANGE, AQUA, YELLOW, PINK)
MARKERS = ("o", "s", "^", "D", "v")
GRAY = "#666666"


def newest(campaign, experiment, name):
    """{seed: newest finished run path}"""
    found = {}
    for status in sorted((campaign / experiment / name).glob("seed_*/*/status.json")):
        if cp.read_json(status)["status"] == "completed":
            found[int(status.parts[-3].split("_")[1])] = status.parent
    return found


def rows_of(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def bars(ax, labels, values, errors, color=BLUE):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, xerr=errors, color=color, height=0.55, ecolor=GRAY, capsize=2)
    for yi, v, e in zip(y, values, errors):
        ax.text(v + e + 1, yi, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 110)


def lines(ax, series, x_label, y_label):
    """series: {label: (x, y)}. Color and marker shape both show which line is which."""
    for k, (label, (x, y)) in enumerate(series.items()):
        ax.plot(x, y, color=COLORS[k], marker=MARKERS[k], markersize=5, linewidth=2, label=label)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(frameon=False, fontsize=8)


def make_plots(campaign, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b0b0b0", "xtick.color": GRAY, "font.size": 9})
    folder = campaign / "plots"
    folder.mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        for ending in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{ending}", dpi=160)
        plt.close(fig)

    def attempt(function):
        try:
            function()
        except Exception as error:
            print("plot skipped:", function.__name__, repr(error))
            plt.close("all")

    chosen = next(iter(tables["distribution"]), None)

    def comparison():
        labels, values, errors = [], [], []
        base = tables["projection"]["baselines_data0"]["test"]
        for key, label in (("P1_hungarian_on_C", "Hungarian on C"),
                           ("P2_random_scores_mask", "Random scores + mask"),
                           ("P3_uniform_compatible", "Random compatible")):
            labels.append(label); values.append(100 * base[key]["valid_mean"])
            errors.append(100 * base[key]["valid_seed_std"])
        model = tables["projection"][chosen]["test"]
        for key, label in (("P4_plain", "Model A"), ("P5_soft", "Model A + soft C"),
                           ("P6_hard", "Model A + mask")):
            labels.append(label); values.append(100 * model[key]["valid_mean"])
            errors.append(100 * model[key]["valid_seed_std"])
        fig, ax = plt.subplots(figsize=(7, 3.4))
        bars(ax, labels, values, errors)
        ax.set_xlabel("Valid solutions, % (512 test pairs; bars: spread over 3 seeds)")
        save(fig, "1_model_vs_baselines")

    def path_lengths():
        path = newest(campaign, "signed_targets", "path_lengths")[0]
        arrays = np.load(path / "generator_norms.npz")
        fig, ax = plt.subplots(figsize=(6, 3.4))
        for k, (name, label) in enumerate((("fixed", "fixed sign"), ("random_sign", "random sign"),
                                           ("nearest_sign", "nearest sign"))):
            ax.hist(arrays[f"n6_{name}"], bins=60, density=True, histtype="step", linewidth=2,
                    color=COLORS[k], label=label, linestyle=("-", "--", "-")[k])
        ax.set_xlabel("Path length (size of the generator), 6 nodes")
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
        save(fig, "2_path_lengths")

    def curves():
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, names, title in ((axes[0], ("T1_C_fixed", "T2_CD_fixed"), "Fixed sign"),
                                 (axes[1], ("T3_C_nearest", "T4_CD_nearest"), "Nearest sign")):
            for k, name in enumerate(names):
                paths = newest(campaign, "signed_targets", name)
                path = paths[min(paths)]
                zero = cp.read_json(path / "metrics.json")["val"]["zero_generator_loss"]
                zero_train = cp.read_json(path / "metrics.json")["train"]["zero_generator_loss"]
                history = rows_of(path / "training_history.csv")
                val = [(int(h["epoch"]), float(h["val"]) / zero) for h in history if h.get("val")]
                train = np.array([float(h["flow_matching"]) for h in history])
                train = train[: len(train) // 25 * 25].reshape(-1, 25).mean(1) / zero_train
                label = "C only" if "_C_" in name else "C and D"
                ax.plot(*zip(*val), color=COLORS[k], linewidth=2, label=f"{label}, validation")
                ax.plot(25 * np.arange(1, len(train) + 1), train, color=COLORS[k], linewidth=1,
                        linestyle=":", label=f"{label}, training")
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.legend(frameon=False, fontsize=8)
        axes[0].set_ylabel("Loss / loss of predicting zero")
        axes[0].set_ylim(0, 1.05)
        save(fig, "3_learning_curves")

    def ablation():
        table = tables["training"]
        groups = (("expressivity/E1_direct_fixed", "Direct"),
                  ("expressivity/E2_bracket_distinct_fixed", "Pure bracket, distinct"),
                  ("signed_targets/T2_CD_fixed", "Hybrid, distinct"),
                  ("expressivity/E4_bracket_repeated_fixed", "Pure bracket, repeated"),
                  ("expressivity/E5_hybrid_repeated_fixed", "Hybrid, repeated"))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
        bars(axes[0], [g[1] for g in groups], [100 * table[g[0]]["test_valid_solution_rate"] for g in groups],
             [100 * table[g[0]]["test_valid_solution_rate_std"] for g in groups])
        axes[0].set_xlim(0, 60)
        axes[0].set_xlabel("Valid solutions on test pairs, %")
        y = np.arange(len(groups))[::-1]
        loss = [table[g[0]]["test_flow_matching_loss"] for g in groups]
        axes[1].barh(y, loss, color=BLUE, height=0.55)
        for yi, v in zip(y, loss):
            axes[1].text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=8,
                         bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        bound = tables["bound"]["bound_E4_bracket_repeated_fixed"][0]["test"]["bound"]
        axes[1].axvline(bound, color=GRAY, linestyle="--", linewidth=1)
        axes[1].text(bound, len(groups) - 0.45, f" bound for repeated: {bound:.3f}", fontsize=8, color=GRAY)
        axes[1].set_yticks(y, [])
        axes[1].set_ylim(-0.6, len(groups) - 0.1)
        axes[1].set_xlabel("Flow matching loss on test pairs")
        save(fig, "4_bracket_ablation")

    def temperature():
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        sweeps = [r for p in newest(campaign, "stochastic", chosen).values()
                  for r in rows_of(p / "temperature_sweep.csv")]
        for ax, start in zip(axes, ("random", "model")):
            series = {}
            for schedule in ("fixed", "anneal"):
                groups = defaultdict(list)
                for r in sweeps:
                    if r["start"] == start and r["schedule"] == schedule:
                        groups[float(r["temperature"])].append(float(r["within_0.5"]))
                xs = sorted(groups)
                series[f"{schedule} temperature"] = (
                    np.arange(len(xs)), [100 * np.mean(groups[x]) for x in xs])
            lines(ax, series, "Temperature", "Within distance 0.5 of a signed permutation, %")
            ax.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
            ax.set_title("Random start" if start == "random" else "Model A start")
            ax.set_ylim(0, 105)
        axes[1].set_ylabel("")
        save(fig, "5_temperature_concentration")

    def energy_and_distance():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        labels = {"S2": "random start, descent", "S3": "random start, with noise",
                  "S5": "Model A start, descent", "S6": "Model A start, with noise"}
        paths = list(newest(campaign, "stochastic", chosen).values())
        for k, (group, label) in enumerate(labels.items()):
            mean = defaultdict(list)
            for p in paths:
                for r in rows_of(p / "energy_curves.csv"):
                    if r["group"] == group:
                        mean[int(r["step"])].append(float(r["graph"]))
            xs = sorted(mean)
            axes[0].plot(xs, [np.mean(mean[x]) for x in xs], color=COLORS[k], linewidth=2, label=label,
                         linestyle=("-", "--", "-", "--")[k])
        axes[0].set_xlabel("Refinement step")
        axes[0].set_ylabel("Graph energy (mean over test pairs)")
        axes[0].legend(frameon=False, fontsize=8)
        order = {"S1": "random, none", "S2": "random, descent", "S3": "random, noise",
                 "S4": "model, none", "S5": "model, descent", "S6": "model, noise"}
        for k, (group, label) in enumerate(order.items()):
            d = np.sort([float(r["signed_permutation_distance"]) for p in paths
                         for r in rows_of(p / "sample_results.csv") if r["group"] == group])
            axes[1].plot(d, np.arange(1, len(d) + 1) / len(d), color=COLORS[k % 3], linewidth=2,
                         linestyle="--" if k < 3 else "-", label=label)
        axes[1].set_xlabel("Distance to the nearest signed permutation")
        axes[1].set_ylabel("Share of samples at or below")
        axes[1].legend(frameon=False, fontsize=8)
        save(fig, "5b_energy_and_endpoint_distance")

        fig, ax = plt.subplots(figsize=(7, 3))
        table = tables["stochastic"][chosen]
        bars(ax, [order[g] for g in order], [100 * table[g]["valid"] for g in order],
             [100 * table[g]["valid_std"] for g in order])
        ax.set_xlabel("Valid solutions after Hungarian step, %")
        save(fig, "5c_refinement_valid_rate")

    def integration():
        rows = tables["integration"][f"{chosen}_test"]["rows"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for k, method in enumerate(("euler", "exponential", "cayley", "givens_full", "givens_top5")):
            group = [r for r in rows if r["method"] == method]
            for ax, key in ((axes[0], "error_median"), (axes[1], "valid")):
                ax.plot([r["seconds"] for r in group],
                        [r[key] * (100 if key == "valid" else 1) for r in group],
                        color=COLORS[k], marker=MARKERS[k], linewidth=1.5, label=method.replace("_", " "))
        axes[0].set_yscale("log")
        axes[0].set_ylabel("Median distance to fine reference")
        axes[1].set_ylabel("Valid solutions, %")
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xlabel("Seconds for 512 pairs (model + steps)")
        axes[1].set_ylim(0)
        axes[0].legend(frameon=False, fontsize=8)
        save(fig, "6_integration_accuracy_vs_time")

        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        methods = ("exponential", "cayley", "givens_full", "givens_top10pct", "givens_top25pct")
        series = {}
        for method in methods:
            group = [r for r in tables["scaling"] if r["method"] == method]
            series[method.replace("_", " ")] = ([int(r["n"]) for r in group],
                                                [float(r["milliseconds_per_matrix"]) for r in group])
        lines(ax, series, "Matrix size n", "Milliseconds per matrix, one step")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        save(fig, "6b_step_time_vs_size")

    def best_of_k():
        table = tables["distribution"][chosen]
        ks = (1, 4, 16, 64)
        names = (("random_compatible", "random compatible"), ("hungarian_on_C", "Hungarian on C"),
                 ("model", "Model A"), ("model_hard", "Model A + mask"),
                 ("model_refined", "Model A + refinement"))
        fig, ax = plt.subplots(figsize=(6, 3.8))
        lines(ax, {label: (ks, [100 * table[n][f"best_of_{k}"] for k in ks]) for n, label in names},
              "Number of samples K", "Pairs with a valid solution among K samples, %")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, ks)
        ax.set_ylim(0, 103)
        save(fig, "7_best_of_k")

    def distributions():
        table = tables["distribution"][chosen]
        names = (("exact_uniform", "Perfect uniform sampler"), ("random_compatible", "Random compatible"),
                 ("model", "Model A"), ("model_hard", "Model A + mask"),
                 ("model_refined", "Model A + refinement"), ("hungarian_on_C", "Hungarian on C"),
                 ("random", "Random"))
        fig, ax = plt.subplots(figsize=(7, 3.4))
        y = np.arange(len(names))[::-1]
        for k, (key, label, color) in enumerate((("tv", "all outputs", BLUE),
                                                 ("tv_valid_only", "valid outputs only", ORANGE))):
            values = [table[n][key] for n, _ in names]
            ax.barh(y + (0.18 if k == 0 else -0.18), values, height=0.3, color=color, label=label)
            for yi, v in zip(y, values):
                ax.text(v + 0.01, yi + (0.18 if k == 0 else -0.18), f"{v:.2f}", va="center", fontsize=7)
        ax.set_yticks(y, [n[1] for n in names])
        ax.set_xlabel("Total variation distance from uniform over valid solutions (lower is better)")
        ax.set_xlim(0, 1.15)
        ax.legend(frameon=False, fontsize=8)
        save(fig, "8_conditional_distributions")

    for plot in (comparison, path_lengths, curves, ablation, temperature, energy_and_distance,
                 integration, best_of_k, distributions):
        attempt(plot)
