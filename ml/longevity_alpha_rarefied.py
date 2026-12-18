"""
Longevity Village Analysis: sequencing depth and depth-controlled alpha diversity
(response to review, 2026-12).

  1. Per-sample sequencing depth (all reads, genus-classified reads) by group.
  2. Alpha diversity after repeated rarefaction (N_ITER draws without
     replacement, per-sample mean across draws):
       - genus level (unclassified reads kept as one category, as in Fig. S2)
       - ASV level
     at 10,000 reads (main) and 5,000 reads (keeps more low-depth RC samples).
  3. Unrarefied richness adjusted for log10 depth (OLS), as a cross-check.

Groups: DS young (20-39), DS older adults (60+), RC older adults.

Usage:
    python -m ml.longevity_alpha_rarefied
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from ml.config import RANDOM_STATE
from ml.longevity_config import LONGEVITY_ASV_TABLE, LONGEVITY_OUT, LONGEVITY_TAXONOMY
from ml.longevity_muan import get_age_groups, load_all_data

OUT = LONGEVITY_OUT
DEPTHS = (10_000, 5_000)
N_ITER = 100
GROUP_ORDER = ["DS young", "DS elderly", "RC elderly"]
GROUP_LABEL = {"DS young": "DS young", "DS elderly": "DS older adults",
               "RC elderly": "RC older adults"}


def load_counts(samples):
    """ASV and genus count tables (samples x features) for the given samples."""
    asv = pd.read_csv(LONGEVITY_ASV_TABLE, sep="\t", index_col=0)
    asv = asv.drop(columns=[c for c in asv.columns if c == "sequence"])
    tax = pd.read_csv(LONGEVITY_TAXONOMY, sep="\t", index_col=0)
    common = asv.index.intersection(tax.index)
    asv = asv.loc[common, list(samples)]
    genus = asv.groupby(tax.loc[common, "Genus"].fillna("Unclassified")).sum()
    return asv.T, genus.T


def rarefy_once(values, depth, rng):
    """One draw of `depth` reads without replacement per row (rows >= depth only)."""
    out = np.zeros_like(values)
    for i, row in enumerate(values):
        nz = np.flatnonzero(row)
        out[i, nz] = rng.multivariate_hypergeometric(row[nz], depth)
    return out


def shannon(counts):
    p = counts / counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)


def repeated_rarefaction(counts, depth, n_iter, seed):
    """Mean Shannon / observed per sample over n_iter draws, plus per-draw test P."""
    keep = counts.sum(axis=1) >= depth
    values = counts.loc[keep].values.astype(np.int64)
    rng = np.random.default_rng(seed)
    sh = np.zeros((n_iter, len(values)))
    ob = np.zeros((n_iter, len(values)))
    for k in range(n_iter):
        r = rarefy_once(values, depth, rng)
        sh[k], ob[k] = shannon(r), (r > 0).sum(axis=1)
    idx = counts.index[keep]
    return (pd.DataFrame({"shannon": sh.mean(0), "observed": ob.mean(0)}, index=idx),
            pd.DataFrame(sh.T, index=idx), pd.DataFrame(ob.T, index=idx))


def compare(metric, groups):
    """Kruskal-Wallis across 3 groups + Mann-Whitney DS older vs RC (and DS young vs each)."""
    data = {g: metric[groups.reindex(metric.index) == g].values for g in GROUP_ORDER}
    res = {f"n_{g}": len(v) for g, v in data.items()}
    res.update({f"median_{g}": float(np.median(v)) for g, v in data.items()})
    res["kw_p"] = float(stats.kruskal(*data.values()).pvalue)
    res["mw_p_DSold_vs_RC"] = float(stats.mannwhitneyu(
        data["DS elderly"], data["RC elderly"]).pvalue)
    res["mw_p_DSyoung_vs_DSold"] = float(stats.mannwhitneyu(
        data["DS young"], data["DS elderly"]).pvalue)
    res["mw_p_DSyoung_vs_RC"] = float(stats.mannwhitneyu(
        data["DS young"], data["RC elderly"]).pvalue)
    return res


def per_draw_p(draws, groups):
    """Range of DS-older-vs-RC Mann-Whitney P across individual rarefaction draws."""
    g = groups.reindex(draws.index)
    ps = [stats.mannwhitneyu(draws.loc[g == "DS elderly", k],
                             draws.loc[g == "RC elderly", k]).pvalue for k in draws.columns]
    return {"min": float(np.min(ps)), "median": float(np.median(ps)),
            "max": float(np.max(ps)), "frac_below_0.05": float(np.mean(np.array(ps) < 0.05))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, genus_rel, _ = load_all_data()
    groups = get_age_groups(meta)
    groups = groups[groups.isin(GROUP_ORDER)]
    asv, genus = load_counts(groups.index)
    summary = {}

    # 1. Depth
    depth = pd.DataFrame({
        "group": groups, "total_reads": asv.sum(axis=1),
        "genus_classified_reads": genus.drop(columns="Unclassified").sum(axis=1)})
    depth.to_csv(OUT / "depth_per_sample.csv")
    d = {}
    for col in ("total_reads", "genus_classified_reads"):
        q = depth.groupby("group")[col].describe(percentiles=[.25, .5, .75])
        d[col] = q.loc[GROUP_ORDER, ["count", "min", "25%", "50%", "75%", "max"]].round(0).to_dict("index")
        d[col]["mw_p_DSold_vs_RC"] = float(stats.mannwhitneyu(
            depth.loc[depth.group == "DS elderly", col], depth.loc[depth.group == "RC elderly", col]).pvalue)
        for t in DEPTHS:
            d[col][f"below_{t}"] = depth[depth[col] < t].groupby("group").size().reindex(GROUP_ORDER, fill_value=0).to_dict()
    summary["depth"] = d

    # Unrarefied (reproduces Fig. S2: genus_rel incl. Unclassified)
    g_rel = genus_rel.loc[groups.index]
    unr = pd.DataFrame({"shannon": g_rel.apply(lambda r: stats.entropy(r[r > 0]), axis=1),
                        "observed": (g_rel > 0).sum(axis=1)})
    summary["unrarefied_genus"] = {m: compare(unr[m], groups) for m in unr}

    # 3. Depth-adjusted unrarefied richness, DS older vs RC
    df = unr.join(depth).query("group in ['DS elderly', 'RC elderly']").copy()
    df["log_depth"] = np.log10(df["total_reads"])
    df["rc"] = (df["group"] == "RC elderly").astype(int)
    adj = {}
    for m in ("observed", "shannon"):
        fit = smf.ols(f"{m} ~ rc + log_depth", data=df).fit()
        adj[m] = {"coef_rc": float(fit.params["rc"]), "p_rc": float(fit.pvalues["rc"]),
                  "coef_log_depth": float(fit.params["log_depth"]), "p_log_depth": float(fit.pvalues["log_depth"])}
    summary["unrarefied_depth_adjusted_OLS"] = adj

    # 2. Repeated rarefaction
    per_sample = []
    for level, counts in (("genus", genus), ("asv", asv)):
        for t in DEPTHS:
            mean, sh_draws, ob_draws = repeated_rarefaction(counts, t, N_ITER, RANDOM_STATE)
            key = f"rarefied_{level}_{t}"
            summary[key] = {m: compare(mean[m], groups) for m in mean}
            summary[key]["per_draw_p_DSold_vs_RC"] = {
                "shannon": per_draw_p(sh_draws, groups), "observed": per_draw_p(ob_draws, groups)}
            per_sample.append(mean.add_prefix(f"{level}_{t}_"))
            print(f"  {key}: done")
    pd.concat(per_sample, axis=1).join(groups.rename("group")).to_csv(OUT / "alpha_rarefied_per_sample.csv")

    with open(OUT / "alpha_rarefied_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
