"""Makes the tables and figures of the report from the CSV files in ../results.

Run from the src folder after benchmark.py:   python plots.py
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import mannwhitneyu

from functions import DIMENSIONS, FUNCTIONS, get_function

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
TABLES = os.path.join(RESULTS, "tables")
FIGURES = os.path.join(RESULTS, "figures")
COLOURS = {"GA": "#257de0", "MA": "#f47230", "SA": "#00b894"}
ALGORITHMS = ["GA", "MA", "SA"]
NAMES = list(FUNCTIONS)
FLOOR = 1e-16   # values are drawn on a log scale, so 0 is drawn as 1e-16


def panels():
    """A 2 x 3 grid: five panels for the functions, the sixth one for the legend."""
    fig, grid = plt.subplots(2, 3, figsize=(12, 7))
    axes = [grid[0][0], grid[0][1], grid[0][2], grid[1][0], grid[1][1]]
    grid[1][2].axis("off")
    return fig, axes, grid[1][2]


def add_legend(axes, spare):
    """Put the legend of the first panel in the empty sixth panel."""
    handles, labels = axes[0].get_legend_handles_labels()
    spare.legend(handles, labels, loc="center", fontsize=14, frameon=False)


def save_figure(fig, name):
    """Save a figure at 300 dpi and close it."""
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, name), dpi=300)
    plt.close(fig)
    print("saved", name)


def summary_table(runs):
    """Success rate and mean, median, std, best and worst final f per case."""
    rows = []
    for (name, d, algorithm), group in runs.groupby(["function", "d", "algorithm"], sort=False):
        reached = group["evals_to_target"].dropna()
        rows.append({
            "function": name, "d": d, "algorithm": algorithm,
            "success_%": round(100 * group["success"].mean()),
            "mean_f": group["best_f"].mean(), "median_f": group["best_f"].median(),
            "std_f": group["best_f"].std(), "best_f": group["best_f"].min(), "worst_f": group["best_f"].max(),
            "mean_evals_to_target": reached.mean() if len(reached) else None,
            "mean_time_ms": 1000 * group["time_s"].mean(),
            "std_time_ms": 1000 * group["time_s"].std(),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(TABLES, "summary.csv"), index=False, float_format="%.4g")
    return table


def winners_table(summary):
    """For each function and size, the algorithm with the lowest median final f."""
    rows = []
    for (name, d), group in summary.groupby(["function", "d"], sort=False):
        best = group.sort_values(["median_f", "mean_f"]).iloc[0]
        rows.append({"function": name, "d": d, "best_median": best["algorithm"]})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(TABLES, "winners.csv"), index=False)
    print(table["best_median"].value_counts().to_string())
    return table


def significance_table(runs):
    """Two-sided Mann-Whitney U test on the final f of each pair of algorithms."""
    rows = []
    for name in NAMES:
        for d in DIMENSIONS:
            case = runs[(runs["function"] == name) & (runs["d"] == d)]
            for a, b in [("MA", "GA"), ("MA", "SA"), ("GA", "SA")]:
                x = case[case["algorithm"] == a]["best_f"]
                y = case[case["algorithm"] == b]["best_f"]
                p = mannwhitneyu(x, y, alternative="two-sided").pvalue
                better = a if x.median() < y.median() else b
                rows.append({"function": name, "d": d, "pair": f"{a} vs {b}", "p_value": p,
                             "lower_median": better, "significant": p < 0.05})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(TABLES, "significance.csv"), index=False, float_format="%.3g")
    return table


def pilot_table(pilot):
    """Median final f (d = 10, seeds 101-105) for each setting tried in the pilot."""
    table = pilot.pivot_table(index=["algorithm", "setting"], columns="function", values="best_f", aggfunc="median")
    table = table[NAMES]
    table.to_csv(os.path.join(TABLES, "pilot.csv"), float_format="%.3g")
    return table


def memory_table(memory):
    """Mean peak memory (MB) per algorithm and size, over the five functions and seeds 1-3."""
    table = memory.pivot_table(index="algorithm", columns="d", values="peak_mb", aggfunc="mean")
    table.to_csv(os.path.join(TABLES, "memory.csv"), float_format="%.4f")
    return table


def figure_memory(memory):
    """Mean peak memory against d, all algorithms on the same axes."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for algorithm in ALGORITHMS:
        data = memory[memory["algorithm"] == algorithm].groupby("d")["peak_mb"].mean()
        ax.plot(data.index, data.values, marker="o", markersize=8, color=COLOURS[algorithm], linewidth=2, label=algorithm)
    ax.set_xticks(DIMENSIONS)
    ax.set_xlabel("d (number of variables)")
    ax.set_ylabel("mean peak memory (MB)")
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "fig_memory.png")


def figure_surfaces():
    """Contour plots of the five functions in 2-D."""
    fig, axes, spare = panels()
    for ax, name in zip(axes, NAMES):
        func, low, high = get_function(name)
        steps = 120
        xs = [low + (high - low) * i / (steps - 1) for i in range(steps)]
        z = [[func([x, y]) for x in xs] for y in xs]
        if name == "Rosenbrock":
            z = [[math.log10(v + 1) for v in row] for row in z]
        ax.contourf(xs, xs, z, levels=30, cmap="viridis")
        ax.set_title(name + (" (log scale)" if name == "Rosenbrock" else ""), fontsize=10)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
    save_figure(fig, "fig_functions_2d.png")


def figure_convergence(curves, d):
    """Median best f against evaluations for one size, one panel per function."""
    fig, axes, spare = panels()
    case = curves[curves["d"] == d]
    for ax, name in zip(axes, NAMES):
        for algorithm in ALGORITHMS:
            data = case[(case["function"] == name) & (case["algorithm"] == algorithm)]
            median = data.groupby("evals")["best_f"].median().clip(lower=FLOOR)
            ax.plot(median.index, median.values, color=COLOURS[algorithm], linewidth=2, label=algorithm)
        ax.set_yscale("log")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("fitness evaluations")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("median best f (log)")
    axes[3].set_ylabel("median best f (log)")
    add_legend(axes, spare)
    save_figure(fig, f"fig_convergence_d{d}.png")


def figure_boxplot(runs, d):
    """Final f of the 10 runs per algorithm, one panel per function."""
    fig, axes, spare = panels()
    case = runs[runs["d"] == d]
    for ax, name in zip(axes, NAMES):
        data = [case[(case["function"] == name) & (case["algorithm"] == a)]["best_f"].clip(lower=FLOOR)
                for a in ALGORITHMS]
        box = ax.boxplot(data, patch_artist=True, widths=0.6)
        ax.set_xticks([1, 2, 3], ALGORITHMS)
        for patch, algorithm in zip(box["boxes"], ALGORITHMS):
            patch.set_facecolor(COLOURS[algorithm])
            patch.set_alpha(0.6)
        ax.set_yscale("log")
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"final best f, d = {d} (log)")
    axes[3].set_ylabel(f"final best f, d = {d} (log)")
    save_figure(fig, f"fig_boxplot_d{d}.png")


def figure_by_size(summary, column, ylabel, filename, log=True):
    """One value per algorithm against the size d, one panel per function."""
    fig, axes, spare = panels()
    for ax, name in zip(axes, NAMES):
        for algorithm in ALGORITHMS:
            data = summary[(summary["function"] == name) & (summary["algorithm"] == algorithm)]
            values = data[column].clip(lower=FLOOR) if log else data[column]
            ax.plot(data["d"], values, marker="o", markersize=7, color=COLOURS[algorithm], linewidth=2, label=algorithm)
        if log:
            ax.set_yscale("log")
        ax.set_xticks(DIMENSIONS)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("d (number of variables)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[3].set_ylabel(ylabel)
    add_legend(axes, spare)
    save_figure(fig, filename)


def figure_time(summary):
    """Mean run time against d, averaged over the five functions."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for algorithm in ALGORITHMS:
        data = summary[summary["algorithm"] == algorithm].groupby("d")["mean_time_ms"].mean()
        ax.plot(data.index, data.values, marker="o", markersize=8, color=COLOURS[algorithm], linewidth=2, label=algorithm)
    ax.set_xticks(DIMENSIONS)
    ax.set_xlabel("d (number of variables)")
    ax.set_ylabel("mean run time (ms)")
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "fig_time.png")


def figure_population():
    """GA and MA population on 2-D Rastrigin (seed 3) at generations 1, 10 and 40."""
    from ga import run_ga
    from ma import run_ma
    func, low, high = get_function("Rastrigin")
    xs = [low + (high - low) * i / 119 for i in range(120)]
    z = [[func([x, y]) for x in xs] for y in xs]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    for row, (run, label) in enumerate([(run_ga, "GA"), (run_ma, "MA")]):
        shots = {}

        def keep(generation, population, best_x, best_f):
            if generation in (1, 10, 40):
                shots[generation] = ([p[:] for p in population], best_x[:], best_f)

        run("Rastrigin", 2, seed=3, on_step=keep)
        for ax, generation in zip(axes[row], (1, 10, 40)):
            population, best_x, best_f = shots[generation]
            ax.contourf(xs, xs, z, levels=25, cmap="viridis")
            ax.scatter([p[0] for p in population], [p[1] for p in population], s=16, color="white", edgecolor="black")
            ax.scatter([best_x[0]], [best_x[1]], s=120, color="red", marker="*")
            ax.set_title(f"{label}, generation {generation}: best f = {best_f:.2g}", fontsize=10)
    save_figure(fig, "fig_population_2d.png")


def main():
    """Make every table and figure."""
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    runs = pd.read_csv(os.path.join(RESULTS, "runs.csv"))
    curves = pd.read_csv(os.path.join(RESULTS, "curves.csv"))
    summary = summary_table(runs)
    winners_table(summary)
    significance_table(runs)
    if os.path.exists(os.path.join(RESULTS, "pilot.csv")):
        print(pilot_table(pd.read_csv(os.path.join(RESULTS, "pilot.csv"))).to_string(float_format="%.3g"))
    figure_surfaces()
    figure_population()
    for d in (10, 20):
        figure_convergence(curves, d)
        figure_boxplot(runs, d)
    figure_by_size(summary, "median_f", "median final f (log)", "fig_median_by_size.png")
    figure_by_size(summary, "success_%", "success rate (%)", "fig_success_by_size.png", log=False)
    figure_time(summary)
    if os.path.exists(os.path.join(RESULTS, "memory.csv")):
        memory = pd.read_csv(os.path.join(RESULTS, "memory.csv"))
        print(memory_table(memory).to_string(float_format="%.4f"))
        figure_memory(memory)


if __name__ == "__main__":
    main()
