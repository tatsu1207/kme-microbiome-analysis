"""
Longevity Village Analysis: PERMANOVA / PERMDISP on rarefied data.

Repeats the three cohort comparisons of Table 2 (Bray-Curtis on genus relative
abundance, 999 permutations) on N_ITER rarefactions to 10,000 reads per sample,
and on the unrarefied data restricted to the same samples.

Usage (set paths in ml/longevity_config.py first):
    cd /path/to/kme-microbiome-analysis
    python -m ml.longevity_permanova_rarefied
"""
import json

import pandas as pd

from ml.config import RANDOM_STATE
from ml.longevity_config import LONGEVITY_OUT
from ml.longevity_muan import get_age_groups, load_all_data
from ml.longevity_sensitivity import load_genus_counts, rarefy
from ml.longevity_table2 import run_factor

DEPTH = 10_000
N_ITER = 5


def main():
    LONGEVITY_OUT.mkdir(parents=True, exist_ok=True)
    meta, genus_rel, _ = load_all_data()
    groups = get_age_groups(meta)
    counts = load_genus_counts()
    counts = counts.loc[counts.index.intersection(genus_rel.index)]
    cohort = meta["cohort"].map({"DS": "DS", "Muan": "RC"})
    subsets = {
        "Cohort (DS vs RC)": cohort,
        "Cohort (RC vs DS older adults)": cohort[groups.isin(["DS elderly", "RC elderly"])],
        "Cohort (RC vs DS, ages 60-69)": cohort[meta["age"].between(60, 69)],
    }
    rows = []
    for k in range(N_ITER):
        rare = rarefy(counts, DEPTH, RANDOM_STATE + k)
        rel = rare.div(rare.sum(axis=1), axis=0)
        for name, lab in subsets.items():
            lab = lab.loc[lab.index.intersection(rel.index)]
            rows.append({"data": "rarefied", "draw": k, **run_factor(name, rel, lab, True)})
            if k == 0:
                rows.append({"data": "unrarefied, same samples", "draw": -1,
                             "n_RC": int((lab == "RC").sum()), "n_DS": int((lab == "DS").sum()),
                             **run_factor(name, genus_rel, lab, True)})
        print(f"  draw {k} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(LONGEVITY_OUT / "permanova_rarefied_draws.csv", index=False)
    summary = df.groupby(["data", "factor"])[
        ["permanova_F", "R2_pct", "permanova_P", "permdisp_F", "permdisp_P", "n", "n_RC", "n_DS"]
    ].agg(["median", "min", "max"])
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
