"""
Longevity Village Analysis: Figure S2 (revised) — sequencing depth and
depth-controlled alpha diversity.

  A. Reads per sample (log scale) by group; dashed line = rarefaction depth.
  B. Shannon index and C. observed genera after rarefaction to 10,000 reads
     (mean of 100 draws per sample; genus level, unclassified reads kept as
     one category). Kruskal-Wallis P in titles; DS older adults vs RC
     Mann-Whitney P in the upper right.

Run longevity_alpha_rarefied.py first. Replaces the unrarefied alpha-diversity
figure of longevity_muan.py (fig3_alpha_diversity) used in the first submission.

Usage:
    python -m ml.longevity_figS2_depth
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from ml.longevity_config import LONGEVITY_OUT
from ml.longevity_muan import COLORS

OUT = LONGEVITY_OUT
DEPTH = 10_000
ORDER = ["DS young", "DS elderly", "RC elderly"]
LABEL = {"DS young": "DS young", "DS elderly": "DS older adults", "RC elderly": "RC older adults"}
COL = {"DS young": COLORS["ds_young"], "DS elderly": COLORS["ds_old"], "RC elderly": COLORS["muan"]}


def p_fmt(p):
    return f"P = {p:.2g}" if p >= 0.001 else f"P = {p:.1e}"


def main():
    depth = pd.read_csv(OUT / "depth_per_sample.csv", index_col=0)
    alpha = pd.read_csv(OUT / "alpha_rarefied_per_sample.csv", index_col=0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1.3, 1, 1]})

    ax = axes[0]
    bins = np.linspace(2, 7, 51)
    for g in ORDER:
        raw = depth.loc[depth.group == g, "total_reads"]
        x = np.log10(raw)
        w = np.full(len(x), 100 / len(x))  # percent of the group's samples
        ax.hist(x, bins=bins, weights=w, histtype="stepfilled", alpha=0.30, color=COL[g])
        ax.hist(x, bins=bins, weights=w, histtype="step", color=COL[g], linewidth=1.3,
                label=f"{LABEL[g]} (n = {len(x):,}; median {raw.median():,.0f})")
    ax.axvline(np.log10(DEPTH), color="black", linestyle="--", linewidth=1)
    n_below = int(((depth.group == "RC elderly") & (depth.total_reads < DEPTH)).sum())
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.text(np.log10(DEPTH) - 0.05, ax.get_ylim()[1] * 0.55,
            f"{DEPTH:,} reads\n({n_below} RC below)", ha="right", va="top", fontsize=8)
    ax.set_xticks(range(2, 8))
    ax.set_xticklabels([f"$10^{k}$" for k in range(2, 8)])
    ax.set_xlabel("Reads per sample")
    ax.set_ylabel("Samples (% of group)")
    ax.set_title("A. Sequencing depth")
    ax.legend(fontsize=8, loc="upper left", frameon=True, framealpha=1, edgecolor="none")
    p_depth = stats.mannwhitneyu(depth.loc[depth.group == "DS elderly", "total_reads"],
                                 depth.loc[depth.group == "RC elderly", "total_reads"]).pvalue
    ax.text(0.98, 0.55, f"DS older adults vs RC:\n{p_fmt(p_depth)}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)

    for ax, col, title in ((axes[1], f"genus_{DEPTH}_shannon", "B. Shannon index"),
                           (axes[2], f"genus_{DEPTH}_observed", "C. Observed genera")):
        data = [alpha.loc[alpha.group == g, col].dropna().values for g in ORDER]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6,
                        flierprops=dict(markersize=2, alpha=0.5),
                        tick_labels=[f"{LABEL[g]}\n(n = {len(d):,})" for g, d in zip(ORDER, data)])
        for patch, g in zip(bp["boxes"], ORDER):
            patch.set_facecolor(COL[g])
            patch.set_alpha(0.6)
        ax.tick_params(axis="x", labelsize=9)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + 0.10 * (ymax - ymin))
        ax.set_title(f"{title}, rarefied to {DEPTH:,} reads\n(Kruskal-Wallis {p_fmt(stats.kruskal(*data).pvalue)})")
        ax.set_ylabel(title.split(". ")[1])
        p = stats.mannwhitneyu(data[1], data[2]).pvalue
        ax.text(0.98, 0.98, f"DS older adults vs RC: {p_fmt(p)}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "figS2_depth_alpha.png", dpi=300)
    fig.savefig(OUT / "figS2_depth_alpha.pdf")
    plt.close(fig)
    print(f"  Saved figS2_depth_alpha.pdf/.png to {OUT}")


if __name__ == "__main__":
    main()
