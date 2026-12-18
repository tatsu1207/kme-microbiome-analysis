"""
Longevity Village Analysis: Figure S3 — volcano plot of the primary differential
abundance test (all prevalent genera, RC vs DS adults aged 60+).

x = Cliff's delta, y = -log10(BH q). Filled points: FDR < 0.05; colour = direction.
Ring around a point: significant in >= 50% of 100 rarefactions to 10,000 reads
(longevity_da_rarefied.py; rings omitted if that output is missing).

Usage:
    python -m ml.longevity_figS3_volcano
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ml.longevity_config import LONGEVITY_OUT
from ml.longevity_muan import load_all_data
from ml.longevity_table_s1 import table_s1

OUT = LONGEVITY_OUT
RC_COLOR, DS_COLOR = "#D9534F", "#5B8FD0"
NEGLIGIBLE = 0.147
# label -> text offset (points) from the point; a leader line joins them
LABELS = {"Limosilactobacillus": (-20, 10), "Lactobacillus": (-30, 12), "Ligilactobacillus": (15, -15),
          "Megasphaera": (-75, 25), "Olsenella": (-60, -25), "Escherichia-Shigella": (15, 10),
          "Methanobrevibacter": (110, -15), "Lachnospira": (40, 30), "Monoglobus": (40, -30),
          "Lachnoclostridium": (45, 30), "Lachnospiraceae UCG-004": (45, 8),
          "Haemophilus": (40, 20), "[Eubacterium] eligens group": (40, 25),
          "Prevotella": (-90, -4), "Megamonas": (-15, 55), "Faecalibacterium": (-120, -14)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, genus_rel, _ = load_all_data()
    da = table_s1(meta, genus_rel).set_index("genus")
    da["mlq"] = -np.log10(da["q_value"])
    sig = da["q_value"] < 0.05
    path = OUT / "da_rarefied_per_genus.csv"
    stable = (pd.read_csv(path, index_col="genus")["frac_draws_q_lt_0.05"].reindex(da.index) >= 0.5
              if path.exists() else None)

    fig, ax = plt.subplots(figsize=(9, 7.8))
    ax.scatter(da.loc[~sig, "cliffs_delta"], da.loc[~sig, "mlq"], s=18, color="0.75", zorder=2)
    col = np.where(da.loc[sig, "cliffs_delta"] > 0, RC_COLOR, DS_COLOR)
    ax.scatter(da.loc[sig, "cliffs_delta"], da.loc[sig, "mlq"], s=26, color=col, zorder=3)
    if stable is not None:
        s = stable.fillna(False)
        ax.scatter(da.loc[s, "cliffs_delta"], da.loc[s, "mlq"], s=80, facecolors="none",
                   edgecolors="black", linewidths=0.8, zorder=4)
    ax.axhline(-np.log10(0.05), color="gray", linestyle=":", linewidth=1)
    for x in (-NEGLIGIBLE, NEGLIGIBLE):
        ax.axvline(x, color="gray", linestyle="--", linewidth=1)
    ax.axvline(0, color="black", linewidth=0.8)

    for g, (dx, dy) in LABELS.items():
        if g not in da.index:
            continue
        x, y = da.loc[g, "cliffs_delta"], da.loc[g, "mlq"]
        ax.annotate(g, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx >= 0 else "right", va="center", fontsize=8,
                    fontstyle="italic", zorder=5,
                    arrowprops=dict(arrowstyle="-", color="0.3", linewidth=0.6, shrinkB=3))

    ax.set_xlabel("Cliff's δ (RC vs DS older adults)")
    ax.set_ylabel("−log$_{10}$ q (Mann-Whitney, BH-FDR)")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=RC_COLOR, markersize=7, label="Higher in RC (q < 0.05)"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor=DS_COLOR, markersize=7, label="Higher in DS (q < 0.05)"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor="0.75", markersize=7, label="q ≥ 0.05"),
               Line2D([0], [0], color="gray", linestyle="--", label=f"|δ| = {NEGLIGIBLE} (negligible)"),
               Line2D([0], [0], color="gray", linestyle=":", label="q = 0.05")]
    if stable is not None:
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
                              markeredgecolor="black", markersize=10,
                              label="q < 0.05 in ≥ 50% of rarefactions"))
    ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              frameon=False, ncol=3)
    ax.set_ylim(0, da["mlq"].max() * 1.12)
    ax.set_xlim(-0.42, 0.52)
    ax.set_title(f"Differential abundance of {len(da)} prevalent genera ({int(sig.sum())} at FDR < 0.05)")
    fig.tight_layout()
    fig.savefig(OUT / "figS3_volcano.png", dpi=300)
    fig.savefig(OUT / "figS3_volcano.pdf")
    plt.close(fig)
    print(f"  Saved figS3_volcano.pdf/.png to {OUT}")


if __name__ == "__main__":
    main()
