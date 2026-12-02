"""Validation-quarter backtest: inverse-volatility portfolios from each model's forecasts, equal
weight, and SPY as a reference.  Uses the main project's backtest functions.
Input: out/vol_predictions.parquet, out/returns.parquet
Output: out/portfolio_metrics.csv, out/portfolio_daily.parquet"""
import os, sys
# Main project code (cs230-filings-risk/): accept it next to this folder or next to cs230-milestone/.
for _p in ("../..", "../cs230-filings-risk", "../../cs230-filings-risk"):
    if os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), _p, "src")):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), _p)); break
else:
    sys.exit("Can't find cs230-filings-risk/ -- put it next to poc_analysis/ or next to cs230-milestone/.")

import numpy as np, pandas as pd
from src.step6_backtest import quarter_windows, portfolio_returns, perf, turnover, sharpe_diff_pvalue

R = pd.read_parquet("out/returns.parquet"); pr = pd.read_parquet("out/vol_predictions.parquet")
wins = quarter_windows(R, sorted(pr.date.unique()))
val = pr[pr.split == "val"]
ports = {}
for m in ["hist_vol", "ridge_sector", "ridge_text", "mlp_text_pca", "mlp_text_full"]:
    ports[f"invvol_{m}"] = {d: (lambda s: s / s.sum())(pd.Series(1 / np.exp(g[m].values), index=g.ticker.values))
                            for d, g in val.groupby("date")}
ports["equal_weight"] = {d: pd.Series(1 / len(g), index=g.ticker.values) for d, g in val.groupby("date")}
daily = pd.DataFrame({k: portfolio_returns(v, wins) for k, v in ports.items()})
daily["spy"] = R["SPY"].reindex(daily.index)
rows = []
for k in daily:
    r = {"portfolio": k, **perf(daily[k].dropna()), "turnover": turnover(ports[k]) if k in ports else np.nan,
         "days": len(daily)}
    if k != "invvol_hist_vol":
        r["p_vs_hist"] = sharpe_diff_pvalue(daily[k], daily["invvol_hist_vol"])
    rows.append(r)
pm = pd.DataFrame(rows); pm.to_csv("out/portfolio_metrics.csv", index=False)
daily.to_parquet("out/portfolio_daily.parquet")
print(daily.index.min().date(), "to", daily.index.max().date())
print(pm.round(4).to_string(index=False))
