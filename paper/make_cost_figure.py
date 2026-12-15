"""Figure 3: time and prompt length per form against the number of sub-calls, English notes
(results/per_run.csv).

  python paper/make_cost_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE, YELLOW, RED, GREEN = "#1f5fbf", "#e3a800", "#d62728", "#5fa65a"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})


def main():
    d = pd.read_csv(HERE.parent / "results" / "per_run.csv")
    d = d[d.language == "english"]
    g = d.groupby(["model", "dependency", "granularity"])[["prompt_chars", "seconds_total",
                                                          "seconds_ideal_parallel"]].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), dpi=200)
    for ax, m in zip(axes[:2], ["llama3.1:8b", "qwen2.5:3b"]):
        ind = g[(g.model == m) & (g.dependency == "independent")]
        ch = g[(g.model == m) & (g.dependency == "chained")]
        ax.plot(ind.granularity, ind.seconds_total, "o-", color=BLUE, label="independent, summed")
        ax.plot(ind.granularity, ind.seconds_ideal_parallel, "o--", color=GREEN, label="independent, ideal parallel")
        ax.plot(ch.granularity, ch.seconds_total, "s-", color=RED, label="chained (sequential)")
        ax.set_title(m, fontsize=8.5); ax.set_xticks([1, 2, 4, 8]); ax.set_xlabel("sub-calls per form")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("seconds per form")
    p = g[g.model == "llama3.1:8b"]
    for dep, c in (("independent", BLUE), ("chained", RED)):
        q = p[p.dependency == dep]
        axes[2].plot(q.granularity, q.prompt_chars / 1000, "o-", color=c, label=dep)
    axes[2].set_title("prompt read per form", fontsize=8.5); axes[2].set_ylabel("thousand characters")
    axes[2].set_xticks([1, 2, 4, 8]); axes[2].set_xlabel("sub-calls per form"); axes[2].grid(alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=7.5, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(HERE / "figures" / "fig_cost.png"); fig.savefig(HERE / "figures" / "fig_cost.pdf")
    print("wrote fig_cost")


if __name__ == "__main__":
    main()
