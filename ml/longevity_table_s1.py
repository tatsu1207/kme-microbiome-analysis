"""
Longevity Village Analysis: Table S1 (differential abundance, RC vs DS 60+).

153 genera at >=10% prevalence across all 2,084 samples; CLR (pseudocount 1e-6),
two-sided Mann-Whitney U with BH-FDR, Cliff's delta with bootstrap 95% CI
(2,000 resamples within cohort), prevalence per group, and the percentage of
100 rarefactions to 10,000 reads with q < 0.05 (longevity_da_rarefied.py).
Same statistics as fig4_differential_abundance in longevity_muan.py, plus
prevalence columns and the formatted supplementary table.

Usage (set paths in ml/longevity_config.py first):
    cd /path/to/kme-microbiome-analysis
    python -m ml.longevity_table_s1
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from ml.config import RANDOM_STATE
from ml.data_join import clr_transform
from ml.longevity_config import LONGEVITY_OUT
from ml.longevity_muan import get_age_groups, load_all_data

OUT = LONGEVITY_OUT


def table_s1(meta, genus_rel):
    """Full-precision differential abundance results, sorted by P."""
    groups = get_age_groups(meta)
    rc = groups[groups == "RC elderly"].index
    ds = groups[groups == "DS elderly"].index

    genus_clr = clr_transform(genus_rel)
    prevalence = (genus_rel > 0).mean(axis=0)
    genera = prevalence[prevalence >= 0.10].index.tolist()

    rows = []
    for genus in genera:
        r, d = genus_clr.loc[rc, genus].values, genus_clr.loc[ds, genus].values
        _, p = stats.mannwhitneyu(r, d, alternative="two-sided")
        delta = (np.sum(r[:, None] > d[None, :])
                 - np.sum(r[:, None] < d[None, :])) / (len(r) * len(d))
        rows.append({
            "genus": genus,
            "clr_diff": r.mean() - d.mean(),
            "mean_rc": r.mean(),
            "mean_ds60": d.mean(),
            "p_value": p,
            "cliffs_delta": delta,
            "prev_ds60": 100 * (genus_rel.loc[ds, genus] > 0).mean(),
            "prev_rc": 100 * (genus_rel.loc[rc, genus] > 0).mean(),
        })
    df = pd.DataFrame(rows)
    _, df["q_value"], _, _ = multipletests(df["p_value"], method="fdr_bh")
    return df.sort_values("p_value").reset_index(drop=True)


def bootstrap_ci(r, d, n_boot=2000, seed=RANDOM_STATE):
    """95% percentile CIs for the mean CLR difference and Cliff's delta (r vs d),
    resampling participants within each cohort."""
    rng = np.random.default_rng(seed)
    nr, nd = len(r), len(d)
    clr, delta = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        rb, db = r[rng.integers(0, nr, nr)], d[rng.integers(0, nd, nd)]
        clr[b] = rb.mean() - db.mean()
        ranks = rankdata(np.concatenate([rb, db]))
        delta[b] = 2 * (ranks[:nr].sum() - nr * (nr + 1) / 2) / (nr * nd) - 1
    return (*np.percentile(clr, [2.5, 97.5]), *np.percentile(delta, [2.5, 97.5]))


def add_uncertainty(df, meta, genus_rel):
    """Bootstrap CIs, plus % of rarefactions with q < 0.05 if longevity_da_rarefied.py was run."""
    groups = get_age_groups(meta)
    clr = clr_transform(genus_rel)
    rc, ds = clr.loc[groups == "RC elderly"], clr.loc[groups == "DS elderly"]
    ci = pd.DataFrame([bootstrap_ci(rc[g].values, ds[g].values) for g in df["genus"]],
                      index=df.index, columns=["clr_lo", "clr_hi", "delta_lo", "delta_hi"])
    df = df.join(ci)
    path = OUT / "da_rarefied_per_genus.csv"
    if path.exists():
        stab = pd.read_csv(path, index_col="genus")["frac_draws_q_lt_0.05"]
        df["rarefied_pct_sig"] = 100 * df["genus"].map(stab)
    else:
        print(f"  {path.name} not found (run longevity_da_rarefied.py); rarefaction column omitted")
    return df


def format_table_s1(df):
    """Rounded, labelled version as published (CLR/delta 2 dp, P/q 4 sig. figs)."""
    sig4 = lambda x: float(f"{x:.4g}")
    return pd.DataFrame({
        "Genus": df["genus"],
        "CLR difference (RC − DS older adults)": df["clr_diff"].round(2),
        "Mean CLR (RC)": df["mean_rc"].round(2),
        "Mean CLR (DS older adults)": df["mean_ds60"].round(2),
        "P value": df["p_value"].map(sig4),
        "FDR q value": df["q_value"].map(sig4),
        "Cliff's delta (RC vs DS older adults)": df["cliffs_delta"].round(2),
        "Cliff's delta 95% CI": [f"{lo:.2f} to {hi:.2f}" for lo, hi in zip(df["delta_lo"], df["delta_hi"])],
        "Prevalence DS older adults (%)": df["prev_ds60"].round(1),
        "Prevalence RC (%)": df["prev_rc"].round(1),
        **({"Rarefactions with q < 0.05 (%)": df["rarefied_pct_sig"].round(0)}
           if "rarefied_pct_sig" in df else {}),
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, genus_rel, _ = load_all_data()
    df = add_uncertainty(table_s1(meta, genus_rel), meta, genus_rel)
    df.to_csv(OUT / "tableS1_full_precision.csv", index=False)
    format_table_s1(df).to_csv(OUT / "tableS1_differential_abundance.csv", index=False)

    sig = df[df["q_value"] < 0.05]
    d = sig["cliffs_delta"].abs()
    print(f"  {len(df)} genera tested, {len(sig)} significant (FDR < 0.05)")
    print(f"  |Cliff's delta| among significant (unrounded): median {d.median():.3f}; "
          f"negligible {(d < 0.147).sum()}, small {((d >= 0.147) & (d < 0.33)).sum()}, "
          f"medium {((d >= 0.33) & (d < 0.474)).sum()}, large {(d >= 0.474).sum()}")
    print(f"  Saved to {OUT}")


if __name__ == "__main__":
    main()
