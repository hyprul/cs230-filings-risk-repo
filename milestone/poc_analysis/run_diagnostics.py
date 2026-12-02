"""Error diagnostics for the validation quarters: bias/variance split of MSE, difference vs. the
naive trailing-volatility forecast with a company-level bootstrap 95% CI, and within-quarter
rank correlation.  Input: out/vol_predictions.parquet  Output: out/vol_diagnostics.csv"""
import numpy as np, pandas as pd

MODELS = ["hist_vol", "ols_hist", "ridge_sector", "ridge_text", "mlp_text_pca", "mlp_text_full"]

pr = pd.read_parquet("out/vol_predictions.parquet"); y = pr.target_logvol.values
va = (pr.split == "val").values; tr = ~va
rng = np.random.default_rng(0)
c = pr.cik.values[va]; uc = np.unique(c); idx = {k: np.where(c == k)[0] for k in uc}
print("mean log-vol train / val:", y[tr].mean().round(3), y[va].mean().round(3))
rows = []
for m in MODELS:
    e = pr[m].values[va] - y[va]
    d = (pr[m].values[va] - y[va]) ** 2 - (pr.hist_vol.values[va] - y[va]) ** 2
    bs = [d[np.concatenate([idx[k] for k in rng.choice(uc, len(uc))])].mean() for _ in range(4000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rho = np.mean([np.corrcoef(g[m], g.target_logvol)[0, 1] for _, g in pr[va].groupby("date")])
    rows.append(dict(model=m, val_mse=(e ** 2).mean(), bias=e.mean(), bias_sq=e.mean() ** 2, var_part=e.var(),
                     d_vs_hist=d.mean(), lo=lo, hi=hi, within_q_corr=rho))
t = pd.DataFrame(rows); t.to_csv("out/vol_diagnostics.csv", index=False)
print(t.round(4).to_string(index=False))
