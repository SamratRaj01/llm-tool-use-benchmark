"""Charts for the small-with-tools experiment, from results/experiment/*.jsonl.

    python charts.py      # writes results/figures/main_*.png

Scores are majority votes per question, with 95% Wilson intervals, as in `experiment.py --summary`.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import experiment as ex  # noqa: E402
from models import resolve  # noqa: E402

FIGS = ex.ROOT / "results" / "figures"
MODELS = {"2B": resolve("small"), "4B": resolve("medium"), "9B": resolve("big")}
COLORS = {"none": "#f47230", "native": "#257de0", "directed": "#00b894"}
NAMES = {"none": "No tools", "native": "Tools", "directed": "Tools, told to search first"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": INK,
                     "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})


def bars(ax, rows, modes, category, width):
    for i, model in enumerate(MODELS.values()):
        present = [m for m in modes if any(r["model"] == model and r["mode"] == m for r in rows)]
        for j, mode in enumerate(present):
            v = ex.majority([r for r in rows if r["model"] == model and r["mode"] == mode
                             and category in (r["category"], "ALL")])
            k, n = sum(v.values()), len(v)
            lo, hi = (100 * e for e in ex.wilson(k, n))
            x, y = i + (j - (len(present) - 1) / 2) * width, 100 * k / n
            ax.bar(x, y, width * 0.92, color=COLORS[mode], zorder=2)
            ax.plot([x, x], [lo, hi], color=INK, lw=1, zorder=3)
            ax.text(x, hi + 2, f"{k}/{n}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
    ax.tick_params(length=0)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def finish(fig, modes, title, note, name):
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold").set_in_layout(False)
    if modes:
        fig.legend([plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in modes], [NAMES[m] for m in modes],
                   loc="upper left", bbox_to_anchor=(0.005, 0.925), ncols=len(modes), frameon=False)
    fig.text(0.01, 0.015, note, color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.87 if modes else 0.95))
    fig.savefig(FIGS / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", FIGS / name)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    rows = ex.rescore(ex.load_rows(sorted(ex.OUT.glob("*.jsonl"))))
    note = "Majority of 3 answers per question. Lines: 95% confidence intervals."

    fig, axes = plt.subplots(1, 4, figsize=(13, 4.8), sharey=True)
    main_rows = [r for r in rows if r["mode"] != "directed"]
    for ax, cat in zip(axes, ["ALL"] + ex.CATEGORIES):
        bars(ax, main_rows, ["none", "native"], cat, 0.42)
        ax.set_title("All questions" if cat == "ALL" else cat.capitalize(), loc="left", fontsize=12)
    finish(fig, ["none", "native"], "Questions answered correctly, by model size and tools", note, "main_scores.png")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    modes = ["none", "native", "directed"]
    bars(ax, rows, modes, "lookup", 0.28)
    finish(fig, modes, "Lookup questions: effect of telling the model to search", note + " The 9B was not run with the instruction.",
           "main_lookup_directed.png")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for label, model in MODELS.items():
        for mode in ("none", "native"):
            g = [r for r in rows if r["model"] == model and r["mode"] == mode]
            v = ex.majority(g)
            x, y = sum(r["latency_s"] for r in g) / len(g), 100 * sum(v.values()) / len(v)
            ax.scatter(x, y, s=90, color=COLORS[mode], zorder=3)
            ax.annotate(f"{label}, {NAMES[mode].lower()}", (x, y), xytext=(8, -5 if (label, mode) == ("4B", "native") else 0), textcoords="offset points", va="center")
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
    ax.set_xlabel("Average seconds per answer")
    ax.set_ylabel("Questions correct")
    ax.tick_params(length=0)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    finish(fig, ["none", "native"], "Score and speed", "Timings are approximate: other work ran on the same Mac.", "main_speed.png")


if __name__ == "__main__":
    main()
