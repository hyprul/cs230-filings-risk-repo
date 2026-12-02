"""Backtest on the validation and test years: inverse-volatility portfolios from each model's
forecasts, equal weight, the Sharpe-loss network, and SPY as a reference.

Usage:  python run_backtest.py
Outputs (out/): portfolio_metrics.csv, portfolio_daily.parquet
"""
import os
import numpy as np, pandas as pd
import common  # noqa: F401  (sets up the import path for src/)
from src.step6_backtest import quarter_windows, portfolio_returns, perf, turnover, sharpe_diff_pvalue

R = pd.read_parquet("out/returns.parquet")
pr = pd.read_parquet("out/vol_predictions.parquet")
wins = quarter_windows(R, sorted(pr["date"].unique()))
ev = pr[pr["split"].isin(["val", "test"])]
split_of = ev.drop_duplicates("date").set_index("date")["split"]

ports = {}
for m in ["hist_vol", "ridge_fund", "mlp_fund", "mlp_text", "mlp_text_change"]:
    ports[f"invvol_{m}"] = {d: (lambda s: s / s.sum())(pd.Series(1 / np.exp(g[m].values), index=g["ticker"].values))
                            for d, g in ev.groupby("date")}
ports["equal_weight"] = {d: pd.Series(1 / len(g), index=g["ticker"].values) for d, g in ev.groupby("date")}
if os.path.exists("out/sharpe_weights.parquet"):
    sw = pd.read_parquet("out/sharpe_weights.parquet")
    ports["sharpe_net"] = {d: pd.Series(g["weight"].values, index=g["ticker"].values) for d, g in sw.groupby("date")}

daily = pd.DataFrame({k: portfolio_returns(v, wins) for k, v in ports.items()})
daily["spy"] = R["SPY"].reindex(daily.index)
daily["split"] = [split_of.asof(t) for t in daily.index]
daily.to_parquet("out/portfolio_daily.parquet")

rows = []
for sp in ("val", "test"):
    ds = daily[daily["split"] == sp]
    for k in [c for c in daily.columns if c != "split"]:
        r = ds[k].dropna()
        row = {"split": sp, "portfolio": k, **perf(r), "days": len(r),
               "turnover": turnover({d: w for d, w in ports[k].items() if split_of.get(d) == sp}) if k in ports else np.nan}
        for ref in ("invvol_hist_vol", "invvol_mlp_fund"):
            if k != ref:
                both = ds[[k, ref]].dropna()
                row[f"p_vs_{ref}"] = sharpe_diff_pvalue(both[k], both[ref])
        rows.append(row)
pm = pd.DataFrame(rows); pm.to_csv("out/portfolio_metrics.csv", index=False)
pd.set_option("display.width", 220)
print(pm.round(4).to_string(index=False))
