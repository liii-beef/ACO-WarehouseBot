"""Experiment driver for ACO-WarehouseBot.

Runs a 2,000-candidate-tour benchmark, parameter sensitivity and an operational
impact model, then writes results.json and all report figures.  Stochastic
methods each evaluate 2,000 candidate tours; ACO + 2-opt additionally runs
local-search reversals, which are counted separately in results.json.

Usage:  python3 run_experiments.py
"""

from __future__ import annotations

import json
import os
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aco_core import (
    make_layouts, run_aco, run_random, run_nearest_neighbor, run_nn_2opt,
    run_sa, run_ga, operational_impact, tour_length,
)

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
RESULT = ROOT / "results.json"     # same directory as demo.html for relative links
FIG.mkdir(parents=True, exist_ok=True)

SEEDS = list(range(1, 11))
BUDGET = 2000                     # candidate tours per stochastic run
COLORS = {
    "Random": "#9AA5AF", "Nearest Neighbor": "#3B6FB6",
    "NN + 2-opt": "#2E9E6B", "Simulated Annealing": "#E5A83B",
    "Genetic Algorithm": "#7B5EA7", "ACO (ours)": "#0F6E7A",
    "ACO + 2-opt": "#E45756",
}


def summarize(values: list[float]) -> dict:
    return {
        "mean": round(st.mean(values), 4),
        "std": round(st.stdev(values), 4) if len(values) > 1 else 0.0,
        "best": round(min(values), 4),
        "worst": round(max(values), 4),
    }


def style_axis(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=13, fontweight="bold", color="#18323A")
    ax.set_xlabel(xlabel, fontsize=10, color="#41545C")
    ax.set_ylabel(ylabel, fontsize=10, color="#41545C")
    ax.tick_params(labelsize=9, colors="#41545C")
    ax.grid(alpha=0.22, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def draw_aisles(ax, coords):
    """Light-grey shelf blocks: an AGV drives along aisles, not through racks."""
    from matplotlib.patches import Rectangle
    for x, y in coords[1:]:
        ax.add_patch(Rectangle((x - 2.6, y - 1.7), 5.2, 3.4,
                               facecolor="#E9EFF1", edgecolor="#C6D2D7",
                               linewidth=0.6, zorder=0))


def draw_orthogonal_tour(ax, coords, path, color, lw=2.4, alpha=1.0,
                         label=None, zorder=3):
    """Closed Manhattan tour: horizontal leg then vertical leg per edge."""
    nodes = list(path) + [path[0]]          # explicit return to the depot
    for k, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
        xa, ya = coords[a]
        xb, yb = coords[b]
        ax.plot([xa, xb, xb], [ya, ya, yb], color=color, lw=lw,
                alpha=alpha, solid_capstyle="round", solid_joinstyle="round",
                zorder=zorder, label=label if k == 0 else None)


# ---------------------------------------------------------------------------
# 1. Fair-budget benchmark
# ---------------------------------------------------------------------------
def benchmark(layouts):
    methods = {
        "Random": lambda wh, s: run_random(wh, s),
        "Nearest Neighbor": lambda wh, s: run_nearest_neighbor(wh, s),
        "NN + 2-opt": lambda wh, s: run_nn_2opt(wh, s),
        "Simulated Annealing": lambda wh, s: run_sa(wh, BUDGET, s,
                                                     T0=10.0, cooling=0.995),
        "Genetic Algorithm": lambda wh, s: run_ga(wh, 20, BUDGET // 20, seed=s),
        "ACO (ours)": lambda wh, s: run_aco(wh, 20, BUDGET // 20, seed=s),
        "ACO + 2-opt": lambda wh, s: run_aco(wh, 20, BUDGET // 20, seed=s,
                                            use_2opt=True),
    }
    out = {}
    traces = {}
    for sname, wh in layouts.items():
        out[sname] = {}
        for mname, fn in methods.items():
            runs = [fn(wh, s) for s in SEEDS]
            stats = summarize([r["score"] for r in runs])
            stats["evaluations"] = runs[0]["evaluations"]
            stats["runtime_s"] = round(st.mean([r["runtime_s"] for r in runs]), 4)
            if "twoopt_reversals" in runs[0]:
                stats["twoopt_reversals"] = round(
                    st.mean([r["twoopt_reversals"] for r in runs]), 1)
            out[sname][mname] = stats

            # Use ONE run per method for every trace of that method.  Mixing
            # best_history from seed 1 with iteration_best from another seed
            # can make "best in iteration" appear below "best so far".
            best_run = min(runs, key=lambda r: r["score"])
            if sname == "Medium" and mname in ("ACO (ours)", "ACO + 2-opt",
                                               "Simulated Annealing",
                                               "Genetic Algorithm"):
                traces[mname] = best_run["best_history"]
            if sname == "Medium" and mname == "ACO (ours)":
                traces["aco_path"] = best_run["path"]
                traces["aco_iter_best"] = best_run["iteration_best"]
    return out, traces


# ---------------------------------------------------------------------------
# 2. Parameter sensitivity (medium order, 10 seeds)
# ---------------------------------------------------------------------------
def sensitivity(wh):
    settings = {
        "alpha": [0.5, 1.0, 2.0],
        "beta": [1.0, 3.0, 5.0, 7.0],
        "evaporation": [0.2, 0.5, 0.8],
        "ants": [5, 10, 20],
        "iterations": [10, 25, 50, 100],
    }
    out, curves = {}, {}
    for param, values in settings.items():
        out[param], curves[param] = {}, {}
        for value in values:
            kw = {"seed": 42, "num_ants": 20, "num_iterations": BUDGET // 20}
            if param == "alpha":
                kw["alpha"] = value
            elif param == "beta":
                kw["beta"] = value
            elif param == "evaporation":
                kw["evaporation"] = value
            elif param == "ants":
                kw["num_ants"] = value
                kw["num_iterations"] = BUDGET // value
            elif param == "iterations":
                kw["num_ants"] = 20
                kw["num_iterations"] = value
            runs = [run_aco(wh, **{**kw, "seed": s}) for s in SEEDS]
            out[param][str(value)] = summarize([r["score"] for r in runs])
            curves[param][str(value)] = runs[0]["best_history"]
    return out, curves


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_warehouse(wh, path):
    coords = wh.coords
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=200)
    draw_aisles(ax, coords)
    draw_orthogonal_tour(ax, coords, path, COLORS["ACO (ours)"], lw=2.3,
                         label="ACO closed tour (aisle path)")
    ax.scatter(coords[1:, 0], coords[1:, 1], s=45, color="#3B6FB6",
               edgecolors="white", linewidths=0.8, zorder=4, label="Pick locations")
    ax.scatter(coords[0, 0], coords[0, 1], s=170, marker="s",
               color="#E45756", edgecolors="white", zorder=5, label="Depot / packing")
    for i in range(1, wh.n):
        ax.annotate(str(i), (coords[i, 0], coords[i, 1]), xytext=(5, 5),
                    textcoords="offset points", fontsize=7, color="#18323A")
    ax.set(xlim=(-3, 74), ylim=(-2, 47), aspect="equal",
           title="Warehouse floor & closed ACO picking tour (20 picks)",
           xlabel="Aisle coordinate x (m)", ylabel="Aisle coordinate y (m)")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    style_axis(ax, ax.get_title(), ax.get_xlabel(), ax.get_ylabel())
    fig.tight_layout()
    fig.savefig(FIG / "warehouse_layout.png", bbox_inches="tight")
    plt.close(fig)


def fig_comparison(benchmark_data):
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6), dpi=200)
    for ax, (sname, methods) in zip(axes, benchmark_data.items()):
        names = list(methods)
        means = [methods[m]["mean"] for m in names]
        errs = [methods[m]["std"] for m in names]
        y = np.arange(len(names))
        ax.barh(y, means, xerr=errs, color=[COLORS[m] for m in names],
                height=0.68, error_kw=dict(ecolor="#5A6B72", lw=1, capsize=3))
        ax.set_yticks(y, [n.replace(" (ours)", "\n(ours)") for n in names], fontsize=8.5)
        ax.invert_yaxis()
        style_axis(ax, f"{sname} order", "Closed tour length (m)", "")
        ax.set_xlim(0, max(means) * 1.16)
    fig.suptitle("Tour length by method (mean ± SD, 10 seeds, 2,000 candidate tours)",
                 fontsize=13, fontweight="bold", color="#18323A", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "method_comparison.png", bbox_inches="tight",
                pad_inches=0.3)
    plt.close(fig)


def fig_convergence(traces):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=200)
    ax = axes[0]
    aco = traces["ACO (ours)"]
    ax.plot(aco, color=COLORS["ACO (ours)"], lw=2.4, label="Best found so far")
    ax.plot(traces["aco_iter_best"], color="#E5A83B", lw=1, alpha=0.75,
            label="Best in this iteration")
    style_axis(ax, "ACO convergence: exploration → exploitation",
               "Iteration", "Tour length (m)")
    ax.legend(fontsize=9)

    ax = axes[1]
    legend = [("ACO + 2-opt (proposed)", "ACO + 2-opt", COLORS["ACO + 2-opt"]),
              ("ACO (tutorial)", "ACO (ours)", COLORS["ACO (ours)"]),
              ("Simulated Annealing", "Simulated Annealing",
               COLORS["Simulated Annealing"]),
              ("Genetic Algorithm", "Genetic Algorithm", COLORS["Genetic Algorithm"])]
    for name, key, color in legend:
        series = traces[key]
        x = np.linspace(0, BUDGET, len(series))
        ax.plot(x, series, label=name, color=color,
                lw=2.4 if "ACO" in name else 1.6)
    nn = traces.get("nn_baseline")
    if nn is not None:
        ax.axhline(nn, color="#3B6FB6", ls="--", lw=1.4, label="Nearest Neighbor")
    style_axis(ax, "Quality vs. evaluation budget", "Candidate tours evaluated",
               "Best tour length (m)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "convergence.png", bbox_inches="tight",
                pad_inches=0.3)
    plt.close(fig)


def fig_sensitivity(data, curves):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), dpi=200)
    panels = [
        ("alpha", "Pheromone weight α", "Tutorial-5 default α = 1"),
        ("beta", "Distance / greedy weight β", "Tutorial-5 default β = 5"),
        ("evaporation", "Evaporation ρ", "Higher ρ forgets old pheromone faster"),
        ("ants", "Ants per iteration", "Iterations = 2,000 / ants (fixed budget)"),
    ]
    for ax, (param, xlabel, note) in zip(axes.ravel(), panels):
        vals = list(data[param])
        means = [data[param][v]["mean"] for v in vals]
        errs = [data[param][v]["std"] for v in vals]
        ax.errorbar([float(v) for v in vals], means, yerr=errs, fmt="o-",
                    color=COLORS["ACO (ours)"], ecolor="#5A6B72", capsize=4, lw=2)
        style_axis(ax, f"{xlabel}\n{note}", xlabel, "Best tour length (m)")
        ax.set_xticks([float(v) for v in vals])
    fig.suptitle("Parameter sensitivity (medium order, mean ± std over 10 seeds)",
                 fontsize=13, fontweight="bold", color="#18323A", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "sensitivity.png", bbox_inches="tight",
                pad_inches=0.25)
    plt.close(fig)


def fig_impact(impact_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=200)
    names = [r["method"] for r in impact_rows]
    times = [r["order_min"] for r in impact_rows]
    costs = [r["annual_cost"] / 1000 for r in impact_rows]
    colors = [COLORS.get(n, "#3B6FB6") for n in names]
    axes[0].bar(names, times, color=colors, width=0.58)
    style_axis(axes[0], "Order completion time (30 picks)", "Method",
               "Minutes per order")
    axes[0].set_ylabel("Minutes per order", fontsize=10, color="#41545C")
    axes[0].tick_params(axis="x", labelrotation=18, labelsize=8.5)
    axes[1].bar(names, costs, color=colors, width=0.58)
    style_axis(axes[1], "Illustrative annual operating cost", "Method",
               "Thousand currency units / year")
    axes[1].tick_params(axis="x", labelrotation=18, labelsize=8.5)
    for ax in axes:
        for c in ax.containers:
            ax.bar_label(c, fmt="%.1f", fontsize=8, padding=2)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.26, top=0.88, wspace=0.32)
    fig.savefig(FIG / "impact.png", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def fig_animation(wh, snapshots):
    """Lightweight GIF showing the best closed aisle tour improving."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    coords = wh.coords
    fig, ax = plt.subplots(figsize=(7.4, 5.0), dpi=110)
    draw_aisles(ax, coords)
    ax.scatter(coords[1:, 0], coords[1:, 1], s=18, color="#3B6FB6", zorder=4)
    ax.scatter(coords[0, 0], coords[0, 1], s=70, marker="s",
               color="#E45756", zorder=5)
    title = ax.text(0.5, 1.03, "", transform=ax.transAxes, ha="center",
                    fontsize=12, fontweight="bold", color="#18323A")
    route_lines = []

    def draw(k):
        nonlocal route_lines
        for line in route_lines:
            line.remove()
        it, path, score = snapshots[k]
        draw_orthogonal_tour(ax, coords, path, COLORS["ACO (ours)"], lw=2.2)
        route_lines = list(ax.lines)
        title.set_text(f"ACO closed tour after {it} candidate tours — {score:.1f} m")
        ax.set(xlim=(-3, 74), ylim=(-2, 44), aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#BFC9CE")
        return route_lines + [title]

    anim = FuncAnimation(fig, draw, frames=len(snapshots), interval=900,
                         blit=False)
    anim.save(FIG / "aco_route_animation.gif", writer=PillowWriter(fps=1.1))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    layouts = make_layouts()
    bm, traces = benchmark(layouts)
    traces["nn_baseline"] = bm["Medium"]["Nearest Neighbor"]["mean"]
    sens, sens_curves = sensitivity(layouts["Medium"])

    impact_rows = []
    for name in ["Nearest Neighbor", "NN + 2-opt", "ACO + 2-opt"]:
        imp = operational_impact(bm["Large"][name]["mean"], 30)
        impact_rows.append({"method": name, **{k: round(v, 2) for k, v in imp.items()}})

    snapshots = []
    for it in [0, 5, 10, 20, 40, 70, 99]:
        r = run_aco(layouts["Medium"], 20, it + 1, seed=42)
        snapshots.append(((it + 1) * 20, r["path"], r["score"]))

    payload = {
        "project": "ACO-WarehouseBot",
        "algorithm": "Ant Colony Optimization (Swarm Intelligence, Tutorial 5)",
        "settings": {
            "seeds": SEEDS,
            "evaluation_budget": BUDGET,
            "budget_note": ("2,000 candidate tours per stochastic run; "
                            "ACO + 2-opt adds local-search reversals, counted "
                            "separately as twoopt_reversals."),
            "aco_defaults": {"ants": 20, "iterations": 100, "alpha": 1.0,
                             "beta": 5.0, "evaporation": 0.5, "Q": 100},
        },
        "benchmark": bm,
        "sensitivity": sens,
        "impact": {"scenario": "Large order (30 picks)",
                   "assumptions": {"agv_speed_m_s": 1.2, "pick_seconds": 12,
                                   "orders_per_day": 400, "days_per_year": 300,
                                   "cost_per_hour": 30},
                   "rows": impact_rows},
        "medium_best_path": traces["aco_path"],
        "convergence": {k: v for k, v in traces.items()
                        if k in ("ACO (ours)", "ACO + 2-opt",
                                 "Simulated Annealing", "Genetic Algorithm",
                                 "aco_iter_best")},
    }
    RESULT.write_text(json.dumps(payload, indent=2))

    fig_warehouse(layouts["Medium"], traces["aco_path"])
    fig_comparison(bm)
    fig_convergence(traces)
    fig_sensitivity(sens, sens_curves)
    fig_impact(impact_rows)
    fig_animation(layouts["Medium"], snapshots)

    print(json.dumps({
        "benchmark_medium": bm["Medium"],
        "impact": impact_rows,
        "figures": sorted(p.name for p in FIG.glob("*")),
    }, indent=2))


if __name__ == "__main__":
    main()
