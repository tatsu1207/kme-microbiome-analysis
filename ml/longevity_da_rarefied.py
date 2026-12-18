"""
Longevity Village Analysis: differential abundance under repeated rarefaction
(response to review, 2026-12).

Replaces the single-draw rarefaction of sensitivity analysis (i) with N_ITER
draws: genus-classified reads rarefied to 10,000 without replacement, then the
primary test (Mann-Whitney U on CLR, BH-FDR across the fixed prevalent-genus set)
RC vs DS adults aged 60+, repeated per draw.

Reports per genus: fraction of draws with q < 0.05, median q / CLR difference /
Cliff's delta, and sign agreement with the primary (unrarefied) analysis.
Also a depth-adjusted check on unrarefied data: OLS CLR ~ cohort + log10(depth).

Usage:
    python -m ml.longevity_da_rarefied
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from ml.config import RANDOM_STATE
from ml.data_join import clr_transform
from ml.longevity_config import LONGEVITY_OUT
from ml.longevity_muan import get_age_groups, load_all_data
from ml.longevity_sensitivity import load_genus_counts, mw_da, prevalent_genera, rarefy

OUT = LONGEVITY_OUT
DEPTH = 10_000
N_ITER = 100


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, genus_rel, _ = load_all_data()
    groups = get_age_groups(meta)
    genus_clr = clr_transform(genus_rel)
    genera = prevalent_genera(genus_rel)
    rc_all = groups.index[groups == "RC elderly"]
    ds_all = groups.index[groups == "DS elderly"]

    primary = mw_da(genus_clr, rc_all, ds_all, genera).set_index("genus")
    primary_sig = set(primary.index[primary["q_value"] < 0.05])
    print(f"  Primary: {len(genera)} genera, {len(primary_sig)} significant")

    counts = load_genus_counts()
    counts = counts.loc[counts.index.intersection(groups.index[groups.isin(["RC elderly", "DS elderly"])])]
    classified = counts.drop(columns="Unclassified", errors="ignore")
    test_genera = [g for g in genera if g != "Unclassified"]

    # Repeated rarefaction
    q_draws, d_draws, c_draws, n_sig, overlap = {}, {}, {}, [], []
    for k in range(N_ITER):
        rare = rarefy(classified, DEPTH, RANDOM_STATE + k)
        rare_clr = clr_transform(rare.div(rare.sum(axis=1), axis=0))
        rc, ds = rc_all.intersection(rare.index), ds_all.intersection(rare.index)
        df = mw_da(rare_clr, rc, ds, test_genera).set_index("genus")
        q_draws[k], d_draws[k], c_draws[k] = df["q_value"], df["cliffs_delta"], df["clr_diff"]
        sig = set(df.index[df["q_value"] < 0.05])
        n_sig.append(len(sig))
        overlap.append(len(sig & primary_sig))
        if k == 0:
            n_rc, n_ds = len(rc), len(ds)
    q, d, c = (pd.DataFrame(x) for x in (q_draws, d_draws, c_draws))

    per_genus = pd.DataFrame({
        "primary_q": primary["q_value"], "primary_clr_diff": primary["clr_diff"],
        "primary_cliffs_delta": primary["cliffs_delta"],
        "primary_significant": pd.Series(primary.index.isin(primary_sig), index=primary.index),
        "frac_draws_q_lt_0.05": (q < 0.05).mean(axis=1),
        "median_q": q.median(axis=1), "max_q": q.max(axis=1),
        "median_clr_diff": c.median(axis=1), "median_cliffs_delta": d.median(axis=1),
    })
    per_genus["sign_agrees_primary"] = np.sign(per_genus["median_cliffs_delta"]) == np.sign(per_genus["primary_cliffs_delta"])

    # Depth-adjusted check on unrarefied CLR (genus-classified depth)
    depth = np.log10(classified.sum(axis=1))
    sub = rc_all.union(ds_all)
    X = sm.add_constant(pd.DataFrame({"rc": sub.isin(rc_all).astype(int), "log_depth": depth.reindex(sub).values}, index=sub))
    adj = {}
    for g in genera:
        fit = sm.OLS(genus_clr.loc[sub, g], X).fit()
        adj[g] = (fit.params["rc"], fit.pvalues["rc"])
    adj = pd.DataFrame(adj, index=["adj_coef_rc", "adj_p_rc"]).T
    adj["adj_q_rc"] = multipletests(adj["adj_p_rc"], method="fdr_bh")[1]
    per_genus = per_genus.join(adj)
    per_genus.index.name = "genus"
    per_genus.sort_values("primary_q").to_csv(OUT / "da_rarefied_per_genus.csv")

    p70 = per_genus.loc[per_genus["primary_significant"]]
    p70_t = p70.loc[p70.index != "Unclassified"]
    adj70 = p70.loc[p70["adj_q_rc"] < 0.05]
    summary = {
        "depth": DEPTH, "n_iter": N_ITER, "rc_n": n_rc, "ds_n": n_ds,
        "rc_excluded": int(len(rc_all) - n_rc),
        "n_primary": len(primary_sig), "n_primary_testable": len(p70_t),
        "n_significant_per_draw": {"min": min(n_sig), "median": float(np.median(n_sig)), "max": max(n_sig)},
        "overlap_with_primary_per_draw": {"min": min(overlap), "median": float(np.median(overlap)), "max": max(overlap)},
        "primary_retained_in_all_draws": int((p70_t["frac_draws_q_lt_0.05"] == 1).sum()),
        "primary_retained_ge_95pct": int((p70_t["frac_draws_q_lt_0.05"] >= 0.95).sum()),
        "primary_retained_ge_50pct": int((p70_t["frac_draws_q_lt_0.05"] >= 0.50).sum()),
        "primary_retained_in_no_draw": int((p70_t["frac_draws_q_lt_0.05"] == 0).sum()),
        "primary_sign_agrees": int(p70_t["sign_agrees_primary"].sum()),
        "not_primary_but_sig_ge_50pct": sorted(per_genus.index[~per_genus["primary_significant"]
                                                               & (per_genus["frac_draws_q_lt_0.05"] >= 0.5)]),
        "depth_adjusted_sig": int((per_genus["adj_q_rc"] < 0.05).sum()),
        "depth_adjusted_overlap_primary": len(adj70),
        "depth_adjusted_overlap_sign_agrees": int((np.sign(adj70["adj_coef_rc"]) == np.sign(adj70["primary_clr_diff"])).sum()),
        "lost_lt_50pct_median_abs_primary_delta": float(p70_t.loc[p70_t["frac_draws_q_lt_0.05"] < 0.5, "primary_cliffs_delta"].abs().median()),
    }
    with open(OUT / "da_rarefied_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
