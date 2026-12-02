"""Year-by-year comparison of the text MLP against the fundamentals MLP: difference in MSE with a
95% company-level bootstrap interval, for every validation and test year.

Usage:  python run_by_year.py          (after run_models.py)
Output: out/by_year_ci.csv
"""
import pandas as pd
from common import cluster_bootstrap_ci

pr = pd.read_parquet("out/vol_predictions.parquet")
rows = []
for (sp, yr), g in pr[pr["split"].isin(["val", "test"])].groupby(["split", pr["date"].dt.year]):
    for m in ("mlp_text", "mlp_text_change"):
        e_m = ((g[m] - g["target_logvol"]) ** 2).values
        e_f = ((g["mlp_fund"] - g["target_logvol"]) ** 2).values
        d, lo, hi = cluster_bootstrap_ci(e_m, e_f, g["cik"].values, n=2000)
        rows.append({"split": sp, "year": yr, "model": m, "n": len(g), "d_vs_mlp_fund": d, "lo": lo, "hi": hi})
out = pd.DataFrame(rows)
out.to_csv("out/by_year_ci.csv", index=False)
print(out.round(4).to_string(index=False))
