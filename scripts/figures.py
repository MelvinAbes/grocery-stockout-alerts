from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

OUT = Path("docs")
INK, TEAL, BLUE, GREY = "#122e42", "#006e60", "#45697e", "#647785"
LIGHT = "#e7eeef"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": "white"})


def rates():
    data = pd.read_csv("evidence/holdout_summary.csv").set_index("model")
    rates = data.loc[["historical_rule", "historical_logistic", "morning_logistic"],
                     "actionable_hits_per_100_alerts"]
    fig, ax = plt.subplots(figsize=(8, 2.85))
    fig.subplots_adjust(left=.30, right=.95, top=.73, bottom=.14)
    fig.text(.017, .888, "Morning data added about seven early warnings per 100 checks",
             weight="bold", fontsize=13.1)
    fig.text(.017, .777, "Early warnings per 100 checks, 26 June to 2 July 2024", fontsize=10.4, color=BLUE)
    ax.set_xlim(0, 36)
    ax.set_ylim(-.45, 2.48)
    ax.set_axisbelow(True)
    ax.set_xticks(range(0, 36, 5))
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=GREY, length=0, pad=5, labelsize=10)
    ax.grid(axis="x", color=LIGHT)
    for y, value, label, colour in zip([2, 1, 0], rates, ["Simple rule", "History only", "History + morning"],
                                       ["#869da9", BLUE, TEAL], strict=True):
        ax.barh(y, value, height=.54, color=colour)
        ax.text(-1, y, label, va="center", ha="right", fontsize=11, weight="bold" if y == 0 else "normal")
        ax.text(value + .55, y, f"{value:.2f}", ha="left", va="center", weight="bold", fontsize=11)
    fig.savefig(OUT / "final-comparison.png", dpi=250)
    plt.close(fig)


def flow():
    fig, ax = plt.subplots(figsize=(8, 4.12))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 800), ylim=(0, 412))
    ax.axis("off")

    def box(x, y, w, title, detail, colour=INK, face="#eef3f6"):
        ax.add_patch(FancyBboxPatch((x, y), w, 79, boxstyle="round,pad=0,rounding_size=8",
                                    linewidth=0, facecolor=face))
        ax.text(x + w / 2, y + 55, title, fontsize=11.4, color=colour, weight="bold", ha="center", va="center")
        ax.text(x + w / 2, y + 24, detail, fontsize=10.5, color=colour, ha="center", va="center", linespacing=1.13)

    def arrow(x, y, xx, yy):
        ax.annotate("", (xx, yy), (x, y), arrowprops=dict(arrowstyle="-|>", mutation_scale=13,
                                                          lw=1.45, color=BLUE, shrinkA=1, shrinkB=1))

    box(4, 326, 792, "Check the two FreshRetailNet files in DuckDB",
        "Verify each file, date and hourly record. Choose the city and category on earlier dates.")
    box(4, 219, 245, "Past days", "Use the past 7 and 28 days.\nFit on earlier dates only.")
    box(275, 219, 248, "Today by noon", "Use records through 11:00.\nKeep items in stock at 11:00.")
    box(549, 219, 247, "After noon", "Keep 12:00 to 17:00 stock\nrecords for scoring later.", "#79431a", "#fbf1e4")
    for x in (126, 399, 672):
        arrow(x, 326, x, 299)
    box(4, 111, 519, "Rank eligible products in each store", "Compare the simple rule, history alone and history plus morning.\nOnly the last model uses morning trends.")
    for x in (126, 399):
        arrow(x, 219, x, 191)
    box(4, 3, 380, "Noon list for staff", "Show up to five products per store.\nLeave out the afternoon results.", TEAL, "#e1f3ed")
    box(416, 3, 380, "Check all three lists", "Count correct alerts and early warnings.\nSave the results in CSV files and MLflow.")
    arrow(180, 111, 180, 83)
    arrow(469, 111, 469, 83)
    arrow(672, 219, 672, 83)
    fig.savefig(OUT / "pipeline.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    rates()
    flow()
