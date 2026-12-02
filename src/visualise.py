"""
Build the figures for the Customer Wellbeing Signals project.
Everything is drawn with matplotlib from the model outputs. No AI image generation.

    python src/visualise.py
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

from features import FEATURE_LABELS, build_features
import lightgbm as lgb
import shap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# ---- type -----------------------------------------------------------------
for f in (ROOT / "data").glob("*"):  # noqa
    pass
for p in ["/usr/share/fonts/opentype/inter/Inter-Regular.otf",
          "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
          "/usr/share/fonts/opentype/inter/Inter-Medium.otf",
          "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"]:
    if Path(p).exists():
        fm.fontManager.addfont(p)
mpl.rcParams.update({
    "font.family": "Inter", "font.size": 12.5,
    "axes.edgecolor": "#d9d9d9", "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": "#ededed", "grid.linewidth": 1.0,
    "axes.axisbelow": True, "xtick.color": "#666666", "ytick.color": "#666666",
    "text.color": "#191919", "axes.labelcolor": "#191919",
    "figure.dpi": 150, "savefig.dpi": 150,
})

# ---- palette (from the dataviz skill reference, validated) ----------------
INK, SUB = "#191919", "#666666"
SERIES = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894",
          "yellow": "#f2a600", "magenta": "#ee7fac", "green": "#008a17",
          "violet": "#6a4ce2", "red": "#ec4647"}
TIER_COLORS = {"Reach out now": "#ec4647", "Check in": "#f47230",
               "Keep an eye": "#f2a600", "Doing okay": "#00b894"}
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

metrics = json.loads((OUT / "metrics.json").read_text())
pred = pd.read_parquet(OUT / "test_predictions.parquet")
scores = pd.read_csv(OUT / "customer_scores.csv")


def finish(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def footer(fig, x=0.012):
    fig.text(x, 0.012, "Data: UCI Default of Credit Card Clients (30,000 customers, CC0)."
             "  Behavioural features only. Demographics excluded from the model.",
             fontsize=9.5, color="#9c9c9c")


# =========================================================================
# 1. The idea: a score built from behaviour, split into care tiers
# =========================================================================
def fig_tiers():
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.6, 5.8), width_ratios=[1.35, 1])
    fig.subplots_adjust(left=0.065, right=0.975, top=0.80, bottom=0.14, wspace=0.28)

    # left: score distribution coloured by tier
    bins = np.arange(0, 101, 2)
    for tier, col in TIER_COLORS.items():
        d = pred.loc[pred.tier == tier, "score"]
        axl.hist(d, bins=bins, color=col, alpha=0.9, edgecolor="white", linewidth=0.3)
    axl.set_xlim(0, 100)
    axl.set_xlabel("Wellbeing score   (100 = financially comfortable)")
    axl.set_ylabel("Customers")
    axl.set_title("Score distribution across customers",
                  fontsize=14, color=INK, pad=8, loc="left", fontweight="semibold")
    finish(axl)

    # right: hardship rate by tier (the proof the score means something)
    order = ["Reach out now", "Check in", "Keep an eye", "Doing okay"]
    rates = [metrics["tiers"][t]["hardship_rate"] * 100 for t in order]
    mem = [metrics["tiers"][t]["customers"] for t in order]
    y = np.arange(len(order))[::-1]
    axr.barh(y, rates, color=[TIER_COLORS[t] for t in order], height=0.62,
             zorder=3)
    for yi, r, t, m in zip(y, rates, order, mem):
        axr.text(r + 1.5, yi, f"{r:.0f}%", va="center", ha="left",
                 fontsize=13, color=INK, fontweight="semibold")
        axr.text(0.5, yi + 0.33, f"{t}  ·  {m:,} customers", va="bottom", ha="left",
                 fontsize=11, color=SUB)
    axr.axvline(metrics["base_hardship_rate"] * 100, color=SUB, lw=1.3, ls=(0, (4, 3)), zorder=2)
    axr.text(metrics["base_hardship_rate"] * 100 + 1, -0.62, "portfolio average 22%",
             fontsize=10, color=SUB, va="center", ha="left")
    axr.set_yticks([])
    axr.set_xlim(0, 80)
    axr.set_ylim(-0.75, 3.9)
    axr.set_xlabel("Hit financial hardship next month")
    axr.set_title("Hardship rate by tier",
                  fontsize=14, color=INK, pad=14, loc="left", fontweight="semibold")
    finish(axr)
    axr.grid(axis="y", visible=False)

    fig.suptitle("Customer wellbeing score and care tiers",
                 x=0.012, y=0.95, ha="left", fontsize=18, color=INK, fontweight="semibold")
    fig.text(0.012, 0.865, "Each customer is scored 0-100 from six months of their own behaviour. "
             "The lower the score, the higher the hardship rate in the next month.",
             fontsize=12, color=SUB)
    footer(fig)
    fig.savefig(FIG / "01_wellbeing_tiers.png", facecolor="white")
    plt.close(fig)


# =========================================================================
# 2. Why behaviour beats a snapshot: reach-out curve vs random
# =========================================================================
def fig_reach():
    p = pred["p"].to_numpy()
    y = pred["y"].to_numpy()
    order = np.argsort(-p)
    frac = np.arange(1, len(y) + 1) / len(y)
    caught = np.cumsum(y[order]) / y.sum()

    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    fig.subplots_adjust(left=0.085, right=0.965, top=0.78, bottom=0.12)
    ax.plot([0, 1], [0, 1], color="#c9c9c9", lw=1.6, ls=(0, (4, 3)), zorder=2)
    ax.plot(frac, caught, color=SERIES["blue"], lw=3, zorder=4)
    ax.fill_between(frac, frac, caught, color=SERIES["blue"], alpha=0.07, zorder=1)

    for k in (10, 20, 30):
        fx = k / 100
        fy = caught[int(len(y) * fx) - 1]
        ax.scatter([fx], [fy], s=70, color=SERIES["blue"], zorder=5, edgecolor="white", linewidth=1.5)
        ax.annotate(f"Reach the lowest {k}%\nfind {fy*100:.0f}% of hardship",
                    (fx, fy), (fx + 0.03, fy - 0.11), fontsize=11, color=INK,
                    ha="left", va="top",
                    arrowprops=dict(arrowstyle="-", color="#bdbdbd", lw=1))
    ax.text(0.62, 0.52, "if we reached out at random", rotation=32,
            color=SUB, fontsize=11, va="bottom")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xticklabels([f"{int(t*100)}%" for t in np.arange(0, 1.01, 0.2)])
    ax.set_yticklabels([f"{int(t*100)}%" for t in np.arange(0, 1.01, 0.2)])
    ax.set_xlabel("Customers we reach out to (lowest scores first)")
    ax.set_ylabel("Share of next-month hardship cases contacted")
    finish(ax)
    fig.suptitle("Hardship cases reached, by outreach size",
                 x=0.012, y=0.95, ha="left", fontsize=18, color=INK, fontweight="semibold")
    fig.text(0.012, 0.86, "Contacting customers lowest-scored first. The lowest-scored 20% contains about half of\n"
             "next month's hardship cases, against 20% if the same number were contacted at random.",
             fontsize=12, color=SUB, linespacing=1.4, va="top")
    footer(fig)
    fig.savefig(FIG / "02_reach_curve.png", facecolor="white")
    plt.close(fig)


# =========================================================================
# 3. What the model listens to (SHAP global importance, plain English)
# =========================================================================
def fig_drivers():
    sv = pd.read_parquet(OUT / "shap_test.parquet")
    imp = sv.abs().mean().sort_values(ascending=False).head(12)[::-1]
    labels = [FEATURE_LABELS[c] for c in imp.index]
    # single-hue sequential ramp: biggest pull (top of chart) = darkest
    cols = [SEQ[min(6, 2 + int(i / 2))] for i in range(len(imp))]

    fig, ax = plt.subplots(figsize=(11.4, 6.8))
    fig.subplots_adjust(left=0.37, right=0.965, top=0.78, bottom=0.10)
    y = np.arange(len(imp))
    ax.barh(y, imp.values, color=cols, height=0.72, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=11.5, color=INK)
    ax.set_xlabel("Average effect on a customer's score  (mean |SHAP|)")
    finish(ax); ax.grid(axis="y", visible=False)
    ax.set_xticks([])
    for yi, v in zip(y, imp.values):
        ax.text(v, yi, f"  ", va="center")
    fig.suptitle("What drives the score",
                 x=0.012, y=0.955, ha="left", fontsize=18, color=INK, fontweight="semibold")
    fig.text(0.012, 0.87, "Feature importance, averaged across the test set. Most of the strongest signals are\n"
             "trends and streaks over six months, not a single month's snapshot.",
             fontsize=12, color=SUB, linespacing=1.4, va="top")
    footer(fig)
    fig.savefig(FIG / "03_what_drives_the_score.png", facecolor="white")
    plt.close(fig)


# =========================================================================
# 4. One customer, told like a story (a real test customer's 6-month trajectory)
# =========================================================================
def fig_customer_story():
    raw = pd.read_csv(ROOT / "data" / "credit_card_clean.csv")
    # pick a "Reach out now" customer whose top reason is a recent slip / coverage drop
    cand = scores[(scores.care_tier == "Reach out now")
                  & (scores.why_1.str.contains("slip|covering|behind|Credit used", case=False))]
    ref = cand.iloc[len(cand) // 2]
    idx = int(ref.customer_ref[1:])
    r = raw.loc[idx]
    months = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
    bill = [r[f"bill_amt{i}"] for i in range(6, 0, -1)]
    paid = [r[f"pay_amt{i}"] for i in range(6, 0, -1)]
    status = [r[c] for c in ["pay_6", "pay_5", "pay_4", "pay_3", "pay_2", "pay_0"]]
    limit = r["limit_bal"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.4), height_ratios=[1, 0.42], sharex=True)
    fig.subplots_adjust(left=0.085, right=0.95, top=0.80, bottom=0.14, hspace=0.18)
    x = np.arange(6)
    ax1.axhline(limit, color=SUB, lw=1.2, ls=(0, (4, 3)))
    ax1.text(5.45, limit * 1.03, f"limit ${limit:,.0f}", color=SUB, fontsize=10,
             va="bottom", ha="right")
    ax1.bar(x - 0.2, bill, width=0.4, color=SERIES["blue"], label="Statement balance", zorder=3)
    ax1.bar(x + 0.2, paid, width=0.4, color=SERIES["aqua"], label="Amount repaid", zorder=3)
    ax1.set_ylabel("Dollars")
    ax1.legend(loc="upper left", frameon=False, fontsize=11)
    ax1.yaxis.set_major_formatter(lambda v, _: f"${v/1000:.0f}k")
    finish(ax1)

    # status strip
    for xi, st in zip(x, status):
        if st <= -1:
            c, t = SERIES["aqua"], "paid"
        elif st == 0:
            c, t = SERIES["yellow"], "revolving"
        else:
            c, t = SERIES["red"], f"{int(st)}m late"
        ax2.add_patch(FancyBboxPatch((xi - 0.38, 0.2), 0.76, 0.6,
                      boxstyle="round,pad=0.02,rounding_size=0.08",
                      facecolor=c, edgecolor="white", linewidth=1.5))
        ax2.text(xi, 0.5, t, ha="center", va="center", color="white",
                 fontsize=10.5, fontweight="semibold")
    ax2.set_ylim(0, 1); ax2.set_yticks([])
    ax2.set_ylabel("Repayment\nstatus", rotation=0, ha="right", va="center", fontsize=11, color=SUB)
    ax2.set_xticks(x); ax2.set_xticklabels(months)
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.grid(False)

    why = [ref.why_1, ref.why_2, ref.why_3]
    fig.suptitle(f"Customer {ref.customer_ref}: six months of balances and repayments",
                 x=0.012, y=0.955, ha="left", fontsize=18, color=INK, fontweight="semibold")
    fig.text(0.012, 0.85,
             f"Score {ref.wellbeing_score}/100  ·  {ref.care_tier}.   "
             f"Top signals: {why[0].lower()}; {why[1].lower()}; {why[2].lower()}.",
             fontsize=12, color=SUB, wrap=True)
    footer(fig)
    fig.savefig(FIG / "04_one_customer_story.png", facecolor="white")
    plt.close(fig)


# =========================================================================
# 5. Fairness audit: the model never sees demographics, so check it stays fair
# =========================================================================
def fig_fairness():
    groups = [("Sex", "sex"), ("Age", "age_band"), ("Education", "education")]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.4), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.70, bottom=0.12, wspace=0.12)
    for ax, (title, key) in zip(axes, groups):
        data = metrics["fairness"][key]
        names = list(data.keys())
        caught = [data[n]["hardship_caught"] * 100 for n in names]
        x = np.arange(len(names))
        ax.bar(x, caught, color=SERIES["blue"], width=0.6, zorder=3)
        for xi, c in zip(x, caught):
            ax.text(xi, c + 1.5, f"{c:.0f}%", ha="center", fontsize=11.5, color=INK, fontweight="semibold")
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11)
        ax.set_title(title, fontsize=13, color=INK, loc="left", pad=6, fontweight="semibold")
        ax.set_ylim(0, 85)
        finish(ax); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Of customers who hit hardship,\nshare flagged in time")
    fig.suptitle("Fairness audit across protected groups",
                 x=0.012, y=0.95, ha="left", fontsize=18, color=INK, fontweight="semibold")
    fig.text(0.012, 0.88, "Sex, age and education are excluded from the model. The share of at-risk customers flagged\n"
             "in time holds roughly level across all three.",
             fontsize=12, color=SUB, linespacing=1.4, va="top")
    footer(fig)
    fig.savefig(FIG / "05_fairness_audit.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_tiers()
    fig_reach()
    fig_drivers()
    fig_customer_story()
    fig_fairness()
    print("figures written to", FIG)
