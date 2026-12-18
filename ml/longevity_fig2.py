"""
Longevity Village Analysis: Figure 2 (top 25 differentially abundant genera).

The 25 most significant genera (Mann-Whitney P, RC vs DS 60+) among the 70
at FDR < 0.05, ordered by CLR difference. Panel A: CLR difference
(RC - DS older adults); panel B: Cliff's delta with the negligible threshold
(|delta| = 0.147). Genera significant by both Mann-Whitney and ANCOM-BC2 but
with opposite sign are marked with a dagger; run longevity_ancombc2.py first
(without its output the daggers are omitted).

Error bars: bootstrap 95% CIs (participants resampled within each cohort,
2,000 draws). Panel C: percentage of N_ITER rarefactions to 10,000 reads in
which the genus stayed at FDR < 0.05 (from longevity_da_rarefied.py; the panel
is omitted if that output is missing).

Usage (set paths in ml/longevity_config.py first):
    cd /path/to/kme-microbiome-analysis
    python -m ml.longevity_fig2
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ml.data_join import clr_transform
from ml.longevity_config import LONGEVITY_OUT
from ml.longevity_muan import get_age_groups, load_all_data
from ml.longevity_table_s1 import bootstrap_ci, table_s1

OUT = LONGEVITY_OUT
N_TOP = 25
NEGLIGIBLE = 0.147
RC_COLOR, DS_COLOR = "#D9534F", "#5B8FD0"


def add_cis(top, meta, genus_rel):
    """Bootstrap 95% CIs (participants resampled within cohort; see longevity_table_s1)."""
    groups = get_age_groups(meta)
    clr = clr_transform(genus_rel)
    rc, ds = clr.loc[groups == "RC elderly"], clr.loc[groups == "DS elderly"]
    ci = pd.DataFrame([bootstrap_ci(rc[g].values, ds[g].values) for g in top["genus"]],
                      index=top.index, columns=["clr_lo", "clr_hi", "delta_lo", "delta_hi"])
    return top.join(ci)


def rarefaction_stability():
    path = OUT / "da_rarefied_per_genus.csv"
    if not path.exists():
        print(f"  {path.name} not found (run longevity_da_rarefied.py); panel C omitted")
        return None
    return pd.read_csv(path, index_col="genus")["frac_draws_q_lt_0.05"]


def sign_discordant(da):
    """Genera significant by both methods with opposite direction."""
    path = OUT / "tableS3_ancombc2.csv"
    if not path.exists():
        print(f"  {path.name} not found (run longevity_ancombc2.py); daggers omitted")
        return set()
    ancom = pd.read_csv(path)
    m = da[da["q_value"] < 0.05].merge(ancom[ancom["diff"].astype(bool)], on="genus")
    return set(m.loc[np.sign(m["clr_diff"]) != np.sign(m["lfc"]), "genus"])


def fig2(da, n_rc, n_ds, meta, genus_rel):
    n_sig = int((da["q_value"] < 0.05).sum())
    top = da[da["q_value"] < 0.05].nsmallest(N_TOP, "p_value").sort_values("clr_diff")
    top = add_cis(top, meta, genus_rel)
    stab = rarefaction_stability()
    dagger = sign_discordant(da)
    labels = [f"{g} †" if g in dagger else g for g in top["genus"]]
    colors = [RC_COLOR if d > 0 else DS_COLOR for d in top["clr_diff"]]
    y = np.arange(len(top))

    if stab is None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 8.2))
        ax3 = None
    else:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 8.2),
                                            gridspec_kw={"width_ratios": [1, 1, 0.35]})
    err = dict(fmt="none", ecolor="black", elinewidth=0.9, capsize=2)

    ax1.barh(y, top["clr_diff"], color=colors, height=0.7)
    ax1.errorbar(top["clr_diff"], y, xerr=[top["clr_diff"] - top["clr_lo"],
                                           top["clr_hi"] - top["clr_diff"]], **err)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10)
    ax1.axvline(0, color="black", linewidth=1)
    ax1.set_xlabel("CLR difference (RC − DS older adults)", fontsize=11)
    ax1.set_title("A. CLR Difference", fontsize=12)

    ax2.barh(y, top["cliffs_delta"], color=colors, height=0.7)
    ax2.errorbar(top["cliffs_delta"], y, xerr=[top["cliffs_delta"] - top["delta_lo"],
                                               top["delta_hi"] - top["cliffs_delta"]], **err)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.axvline(0, color="black", linewidth=1)
    for x in (-NEGLIGIBLE, NEGLIGIBLE):
        ax2.axvline(x, color="gray", linewidth=1, linestyle="--")
    ax2.set_xlabel("Cliff's δ (effect size)", fontsize=11)
    ax2.set_title("B. Cliff's δ", fontsize=12)

    axes = [ax1, ax2]
    if ax3 is not None:
        pct = 100 * stab.reindex(top["genus"]).fillna(0).values
        ax3.barh(y, pct, color="0.55", height=0.7)
        for yi, v in zip(y, pct):
            ax3.text(min(v, 100) + 3 if v < 80 else v - 3, yi, f"{v:.0f}",
                     va="center", ha="left" if v < 80 else "right", fontsize=8,
                     color="black" if v < 80 else "white")
        ax3.set_yticks(y)
        ax3.set_yticklabels([])
        ax3.set_xlim(0, 100)
        ax3.set_xticks([0, 50, 100])
        ax3.set_xlabel("% of rarefactions\nwith FDR < 0.05", fontsize=11)
        ax3.set_title("C. Rarefaction", fontsize=12)
        axes.append(ax3)
    for ax in axes:
        ax.set_ylim(-1, len(top))
        ax.tick_params(axis="x", labelsize=10)

    handles = [Patch(color=RC_COLOR, label="Higher in RC"),
               Patch(color=DS_COLOR, label="Higher in DS"),
               Line2D([0], [0], color="gray", linestyle="--", label=f"|δ| = {NEGLIGIBLE} (negligible)")]
    if dagger:
        handles.append(Line2D([0], [0], color="none", marker="$†$", markerfacecolor="black",
                              markeredgecolor="black", markersize=10,
                              label="sign-discordant with ANCOM-BC2"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=11)
    fig.suptitle(f"Top {N_TOP} Differentially Abundant Genera\n"
                 f"RC (n={n_rc:,}) vs DS Older Adults (n={n_ds}), {n_sig} significant (FDR < 0.05)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "fig2_differential_abundance.png", dpi=300)
    fig.savefig(OUT / "fig2_differential_abundance.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, genus_rel, _ = load_all_data()
    n_rc = int((meta["cohort"] == "Muan").sum())
    n_ds = int(((meta["cohort"] == "DS") & (meta["age"] >= 60)).sum())
    fig2(table_s1(meta, genus_rel), n_rc, n_ds, meta, genus_rel)
    print(f"  Saved fig2_differential_abundance.pdf/.png to {OUT}")


if __name__ == "__main__":
    main()
