"""Reproduce the training curves and summary from the two episode logs."""

import csv
from pathlib import Path
from statistics import median

from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, StrMethodFormatter


HERE = Path(__file__).resolve().parent
WINDOW = 100
BUDGET = 220_000
COLORS = {"TD3": "#007569", "DDPG": "#C34D13"}
INK = "#162C40"
MUTED = "#496075"


def load(name):
    with (HERE / f"{name.lower()}.csv").open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["steps"]) <= BUDGET]
    natural = [r for r in rows if r["start_kind"] == "natural"]
    # Loss is the most recent critic update at each episode end, including assisted episodes.
    losses = [float(r["critic_loss"]) for r in rows
              if int(r["steps"]) > BUDGET - 20_000 and r["critic_loss"]]
    print(f"{name}   {len(rows):,} completed episodes   {len(natural):,} unassisted")
    for event in ("grasped", "placed"):
        hits = [int(r[event]) for r in natural]
        print(f"  {event:<8} {sum(hits):>5,}/{len(hits):,}  ({sum(hits)/len(hits):.4f})"
              f"   last {WINDOW} unassisted   {sum(hits[-WINDOW:])}/{WINDOW}")
    print(f"  Median critic loss over the final 20,000 steps   {median(losses):,.4f}")
    return natural


def curve(rows, event):
    # Begin only when a full window is available. The horizontal axis counts all real steps.
    total = 0
    for i, row in enumerate(rows):
        total += int(row[event])
        if i >= WINDOW:
            total -= int(rows[i - WINDOW][event])
        if i + 1 >= WINDOW:
            yield int(row["steps"]) / 1000, total / WINDOW


def main():
    logs = {name: load(name) for name in COLORS}
    fig = Figure(figsize=(12, 4.8), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.075, right=.97, bottom=.17, top=.68, wspace=.23)
    fig.text(.04, .888, "Pick and place during online training", size=19, weight="bold", color=INK)
    fig.text(.04, .807, f"Rolling success rate   /   Last {WINDOW} unassisted episodes only"
             "   /   Single seed 42", size=11, color=MUTED)
    for ax, event, title in zip(axes, ("grasped", "placed"), ("Grasp", "Placement")):
        ax.set_title(title, loc="left", pad=10, fontsize=14, weight="bold", color=INK)
        ax.set_xlim(0, 252)
        ax.set_ylim(-.04, 1.02)
        ax.xaxis.set_major_locator(FixedLocator([0, 50, 100, 150, 200, BUDGET / 1000]))
        ax.yaxis.set_major_locator(FixedLocator([0, .25, .5, .75, 1]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.set_xlabel("Environment steps (thousands)", labelpad=9, color=MUTED, fontsize=11)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=10, colors=MUTED)
        ax.grid(axis="y", color="#DCE5EB", linewidth=.8)
        ax.axvline(BUDGET / 1000, color="#B5C4D0", linestyle=":", linewidth=1)
        for name, rows in logs.items():
            x, y = zip(*curve(rows, event))
            color = COLORS[name]
            ax.step(x, y, where="post", label=name, color=color, linewidth=1.8)
            ax.scatter(x[-1], y[-1], s=34, color=color, zorder=3)
            ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                        va="center", color=color, fontsize=11, weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2,
               bbox_to_anchor=(.973, .962), frameon=False, fontsize=12, labelcolor=INK)
    fig.savefig(HERE / "learning-curves.png", dpi=180)


if __name__ == "__main__":
    main()
