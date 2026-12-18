"""Summarize results/*.jsonl into tables and charts.

    python analyze.py                       # all result files
    python analyze.py results/2026....jsonl # specific files

Writes results/summary.csv, results/by_category.csv and PNG charts in results/figures/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

# Fixed colour per mode (validated categorical pair; values are labelled on the bars
# because the orange is below 3:1 contrast on white).
MODE_COLORS = {"native": "#257de0", "prompted": "#f47230"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CATEGORY_ORDER = ["single", "parallel", "chain", "no_tool", "missing_args", "tool_error"]
METRICS = ["success", "selection_ok", "args_ok", "answer_ok", "clarify_ok"]


def load(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_json(p, lines=True) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    return df.drop(columns=["messages"], errors="ignore")


def rate(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.astype(bool).mean() * 100) if len(s) else float("nan")


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["model", "mode", "n_tools"]
    summary = df.groupby(keys).agg(
        n=("case_id", "size"),
        **{f"{m}_%": (m, rate) for m in METRICS},
        hallucinated=("hallucinated_tool", "sum"),
        malformed=("malformed", "sum"),
        fabricated=("fabricated_result", "sum"),
        extra_calls=("extra_calls", "sum"),
        avg_latency_s=("latency_s", "mean"),
        avg_steps=("steps", "mean"),
    ).round(1).reset_index()
    by_cat = df.groupby(keys + ["category"]).agg(n=("case_id", "size"), success_pct=("success", rate)).round(1).reset_index()
    return summary, by_cat


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("success rate (%)", color=MUTED)


def plot_by_category(by_cat: pd.DataFrame) -> list[Path]:
    out = []
    for (model, n_tools), g in by_cat.groupby(["model", "n_tools"]):
        cats = [c for c in CATEGORY_ORDER if c in set(g["category"])]
        modes = [m for m in MODE_COLORS if m in set(g["mode"])]
        width = 0.8 / max(len(modes), 1)
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for i, mode in enumerate(modes):
            vals = [g[(g["mode"] == mode) & (g["category"] == c)]["success_pct"].mean() for c in cats]
            xs = [j + (i - (len(modes) - 1) / 2) * width for j in range(len(cats))]
            bars = ax.bar(xs, vals, width * 0.92, color=MODE_COLORS[mode], label=mode, edgecolor="white", linewidth=1)
            for b, v in zip(bars, vals):
                if pd.notna(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(cats)), cats, color=TEXT)
        _style(ax)
        ax.set_title(f"Tool-calling success by category — {model}, {n_tools} tools", loc="left", color=TEXT, fontsize=11, pad=24)
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncols=len(modes))
        fig.tight_layout()
        path = FIGS / f"by_category_{model.replace(':', '_')}_{n_tools}tools.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        out.append(path)
    return out


def plot_vs_tools(summary: pd.DataFrame) -> list[Path]:
    out = []
    for model, g in summary.groupby("model"):
        if g["n_tools"].nunique() < 2:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for mode, gm in g.groupby("mode"):
            gm = gm.sort_values("n_tools")
            ax.plot(gm["n_tools"], gm["success_%"], color=MODE_COLORS.get(mode, TEXT), linewidth=2, marker="o", markersize=7, label=mode)
            last = gm.iloc[-1]
            ax.annotate(f"{mode} {last['success_%']:.0f}%", (last["n_tools"], last["success_%"]),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
        _style(ax)
        ax.set_xlabel("number of tools offered", color=MUTED)
        ax.set_xticks(sorted(g["n_tools"].unique()))
        ax.set_title(f"Success vs number of tools — {model}", loc="left", color=TEXT, fontsize=11)
        ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
        path = FIGS / f"vs_tools_{model.replace(':', '_')}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        out.append(path)
    return out


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or sorted(RESULTS.glob("*.jsonl"))
    if not paths:
        sys.exit("no result files found; run evaluate.py first")
    FIGS.mkdir(parents=True, exist_ok=True)
    df = load(paths)
    summary, by_cat = summarize(df)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    by_cat.to_csv(RESULTS / "by_category.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    for p in plot_by_category(by_cat) + plot_vs_tools(summary):
        print("chart:", p)


if __name__ == "__main__":
    main()
