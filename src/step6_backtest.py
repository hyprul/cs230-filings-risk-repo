"""Step 6: turn volatility forecasts into inverse-volatility portfolios and backtest them.

At each decision date, weights w_i = (1/sigma_i) / sum_j (1/sigma_j) over that quarter's
index members, held (rebalanced daily to constant weights) for the next 63 trading days.
Also evaluates an equal-weight portfolio and, if present, the Sharpe-loss model's weights.

Metrics per split: annualized return, annualized volatility, Sharpe (rf = 0), max drawdown,
average quarterly turnover; plus a circular block bootstrap test of each portfolio's Sharpe
difference vs. the historical-volatility portfolio (in the spirit of Ledoit & Wolf, 2008).

Outputs: artifacts/portfolio_daily_returns.parquet, artifacts/portfolio_metrics.csv

Usage:  python -m src.step6_backtest [--data-dir DIR] [--art-dir DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

VOL_MODELS = ["hist_vol", "ridge_fund", "mlp_fund", "mlp_text", "mlp_text_change"]


def quarter_windows(returns: pd.DataFrame, decision_dates):
    """Holding window for each decision: from the decision date for HORIZON_DAYS trading days,
    cut off at the next decision date so consecutive windows never overlap."""
    idx = returns.index
    ds = sorted(decision_dates)
    out = {}
    for i, d in enumerate(ds):
        p = idx.get_loc(d)
        end = p + C.HORIZON_DAYS
        if i + 1 < len(ds):
            end = min(end, idx.get_loc(ds[i + 1]))
        out[d] = returns.iloc[p:end]
    return out


def portfolio_returns(weights_by_date: dict, windows: dict) -> pd.Series:
    """weights_by_date: date -> pd.Series(weight, index=ticker)."""
    parts = []
    for d, w in weights_by_date.items():
        r = windows[d].reindex(columns=w.index).fillna(0.0)   # missing return -> 0 (documented)
        parts.append(pd.Series(r.values @ w.values, index=r.index))
    return pd.concat(parts).sort_index()


def turnover(weights_by_date: dict) -> float:
    ds = sorted(weights_by_date)
    if len(ds) < 2:
        return np.nan
    tos = []
    for a, b in zip(ds[:-1], ds[1:]):
        wa, wb = weights_by_date[a], weights_by_date[b]
        u = wa.index.union(wb.index)
        tos.append(float((wb.reindex(u).fillna(0) - wa.reindex(u).fillna(0)).abs().sum()))
    return float(np.mean(tos))


def perf(r: pd.Series) -> dict:
    ann_ret = float(r.mean() * 252)
    ann_vol = float(r.std() * np.sqrt(252))
    wealth = (1 + r).cumprod()
    mdd = float((wealth / wealth.cummax() - 1).min())
    return {"ann_return": ann_ret, "ann_vol": ann_vol,
            "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan, "max_drawdown": mdd}


def sharpe_diff_pvalue(ra, rb, n_boot=2000, block=21, seed=C.SEED):
    """Two-sided p-value for Sharpe(ra) - Sharpe(rb) = 0 via circular block bootstrap."""
    rng = np.random.default_rng(seed)
    a, b = ra.values, rb.values
    n = len(a)
    sh = lambda x: x.mean() / x.std(ddof=1)
    obs = sh(a) - sh(b)
    nb = int(np.ceil(n / block))
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        starts = rng.integers(0, n, nb)
        ix = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        diffs[k] = sh(a[ix]) - sh(b[ix])
    centered = diffs - diffs.mean()
    return float(np.mean(np.abs(centered) >= abs(obs)))


def main(data_dir=None, art_dir=None):
    data_dir, art_dir = Path(data_dir or C.DATA), Path(art_dir or C.ART)
    returns = pd.read_parquet(data_dir / "returns.parquet")
    preds = pd.read_parquet(art_dir / "vol_predictions.parquet")
    windows = quarter_windows(returns, sorted(preds["date"].unique()))

    portfolios = {}
    for m in VOL_MODELS:
        if m in preds:
            portfolios[f"invvol_{m}"] = {
                d: (lambda s: s / s.sum())(pd.Series(1.0 / np.exp(g[m].values), index=g["ticker"].values))
                for d, g in preds.groupby("date")}
    portfolios["equal_weight"] = {
        d: pd.Series(1.0 / len(g), index=g["ticker"].values) for d, g in preds.groupby("date")}
    sharpe_w = art_dir / "sharpe_weights.parquet"
    if sharpe_w.exists():
        sw = pd.read_parquet(sharpe_w)
        portfolios["sharpe_net"] = {d: pd.Series(g["weight"].values, index=g["ticker"].values)
                                    for d, g in sw.groupby("date")}

    split_of = preds.drop_duplicates("date").set_index("date")["split"]
    daily, rows = {}, []
    for name, wbd in portfolios.items():
        daily[name] = portfolio_returns(wbd, windows)
    daily = pd.DataFrame(daily)
    daily["split"] = [split_of.asof(t) for t in daily.index]
    daily.to_parquet(art_dir / "portfolio_daily_returns.parquet")

    ref = "invvol_hist_vol"
    for s in ["train", "val", "test"]:
        ds = daily[daily["split"] == s]
        if ds.empty:
            continue
        for name, wbd in portfolios.items():
            r = ds[name].dropna()
            if r.empty:
                continue
            row = {"split": s, "portfolio": name, **perf(r),
                   "turnover": turnover({d: w for d, w in wbd.items() if split_of.get(d) == s})}
            if name != ref and ref in ds:
                both = ds[[name, ref]].dropna()
                row["p_sharpe_vs_histvol"] = sharpe_diff_pvalue(both[name], both[ref])
            rows.append(row)
    met = pd.DataFrame(rows)
    met.to_csv(art_dir / "portfolio_metrics.csv", index=False)
    print(met[met["split"] == "val"].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir")
    ap.add_argument("--art-dir")
    a = ap.parse_args()
    main(a.data_dir, a.art_dir)
