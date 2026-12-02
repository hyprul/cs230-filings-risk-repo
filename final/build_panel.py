"""Build the quarterly (decision date x company) panel from the full-run data (cs230_full.zip).

At the first trading day of each quarter, each company that was an S&P 500 member on that day
(point-in-time list) gets one row, using only information public before that day:
  * its latest 10-K (filed before the date, at most ~15 months old) and the one before it,
  * trailing 63-day realized volatility,
  * financial ratios from the latest annual figures *filed* before the date,
  * GICS sector.
Target: log annualized realized volatility over the next 63 trading days.

Usage:  python build_panel.py DATA_DIR      (DATA_DIR = the unzipped cs230_full folder)
Output: out/panel.parquet, out/returns.parquet, out/panel_summary.csv
"""
import os, sys
import numpy as np, pandas as pd

H = 63                    # trading days per quarter
MAX_AGE = 456             # ignore filings older than ~15 months at the decision date
MIN_PREV_GAP = 200        # "prior filing" must be at least ~7 months older (skips same-year re-files)
ANN = np.sqrt(252)
SPLITS = {"train": range(2015, 2021), "val": range(2021, 2023), "test": range(2023, 2027)}
# Tickers that changed while the company stayed in the index: current -> earlier tickers.
# Each verified in the membership file: the old ticker leaves the index as the new one appears,
# and the SEC CIK (company id) is unchanged.
RENAMES = {"META": ["FB"], "ELV": ["ANTM"], "FI": ["FISV"], "COR": ["ABC"], "EG": ["RE"],
           "RVTY": ["PKI"], "WTW": ["WLTW"], "CPAY": ["FLT"], "GL": ["TMK"], "DINO": ["HFC"],
           "BALL": ["BLL"], "GEN": ["NLOK", "SYMC"], "LHX": ["HRS"], "TFC": ["BBT"], "J": ["JEC"],
           "HWM": ["ARNC"], "RTX": ["UTX"], "BKR": ["BHGE"], "DOC": ["PEAK", "HCP"], "MRSH": ["MMC"],
           "VMRK": ["EQR"], "ECHO": ["SATS"], "EXE": ["CHK"]}
FUND_COLS = ["log_assets", "liab_to_assets", "ltdebt_to_assets", "cash_to_assets", "roa",
             "op_margin", "revenue_growth"]
DURATION = {"revenue", "net_income", "operating_income"}
# XBRL tag priority per item (same order as get_full_data.py collects them).
TAG_PRIORITY = {
    "assets": ["Assets"], "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense",
                "InterestAndDividendIncomeOperating"],
    "long_term_debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "operating_income": ["OperatingIncomeLoss"],
}


def norm(t):
    return str(t).strip().upper().replace(".", "-")


def split_of(year):
    for s, yrs in SPLITS.items():
        if year in yrs:
            return s
    return None


def logvol(x):
    x = x[~np.isnan(x)]
    return float(np.log(np.std(x, ddof=1) * ANN)) if len(x) >= 50 else np.nan


def annual_series(fund):
    """Per (cik, item): one value per fiscal period end, from the first filing that reported it,
    taking XBRL tags in priority order. Returns long frame (cik, item, end, filed, val)."""
    f = fund[fund["form"].isin(["10-K", "10-K/A"]) & (fund["item"] != "shares")].copy()
    for c in ("start", "end", "filed"):
        f[c] = pd.to_datetime(f[c], errors="coerce")
    f = f.dropna(subset=["end", "filed", "val"])
    dur = f["item"].isin(DURATION)
    days = (f["end"] - f["start"]).dt.days
    f = f[~dur | ((days > 330) & (days < 400))]
    rank = {(i, t): k for i, tags in TAG_PRIORITY.items() for k, t in enumerate(tags)}
    f["tag_rank"] = [rank.get((i, t), 99) for i, t in zip(f["item"], f["tag"])]
    f = f.sort_values(["cik", "item", "end", "tag_rank", "filed"])
    f = f.drop_duplicates(["cik", "item", "end"])
    return f[["cik", "item", "end", "filed", "val"]]


def fundamentals_asof(ann, cik, d):
    """Latest annual figures filed before d for one company -> dict of ratios."""
    g = ann.get(cik)
    if g is None:
        return {}
    g = g[g["filed"] < d]
    if g.empty:
        return {}
    latest_end = g["end"].max()
    cur = g[g["end"] == latest_end].set_index("item")["val"]
    v = lambda k: cur.get(k, np.nan)
    assets = v("assets")
    liab = v("liabilities")
    if np.isnan(liab) and not np.isnan(v("equity")):
        liab = assets - v("equity")
    div = lambda a, b: a / b if (not np.isnan(a) and not np.isnan(b) and b > 0) else np.nan
    rev = g[(g["item"] == "revenue")].sort_values("end")
    growth = np.nan
    if len(rev) >= 2:
        r1, r0 = rev.iloc[-1], rev.iloc[-2]
        if 300 < (r1["end"] - r0["end"]).days < 430 and r0["val"] > 0:
            growth = r1["val"] / r0["val"] - 1
    return {"log_assets": np.log(assets) if assets > 0 else np.nan,
            "liab_to_assets": div(liab, assets), "ltdebt_to_assets": div(v("long_term_debt"), assets),
            "cash_to_assets": div(v("cash"), assets), "roa": div(v("net_income"), assets),
            "op_margin": div(v("operating_income"), v("revenue")), "revenue_growth": growth,
            "fund_age_days": (d - latest_end).days}


def main(data_dir):
    os.makedirs("out", exist_ok=True)
    fil = pd.read_parquet(f"{data_dir}/filings.parquet")
    fil["emb_row"] = np.arange(len(fil))
    fil["fd"] = pd.to_datetime(fil["filing_date"])
    px = pd.read_parquet(f"{data_dir}/prices.parquet")
    px.index = pd.to_datetime(px.index).astype("datetime64[ns]")
    px.columns = [norm(c) for c in px.columns]
    uni = pd.read_csv(f"{data_dir}/universe.csv")
    uni["yf"] = uni["yf_ticker"].map(norm)
    mem = pd.read_csv(f"{data_dir}/membership.csv")
    mem["date"] = pd.to_datetime(mem["date"])
    mem = mem.sort_values("date")
    fund = pd.read_parquet(f"{data_dir}/fundamentals_long.parquet")
    ann = {c: g for c, g in annual_series(fund).groupby("cik")}

    aliases = {r.yf: {r.yf, *RENAMES.get(r.yf, [])} for r in uni.itertuples()}
    logret = np.log1p(px.pct_change(fill_method=None))
    px.pct_change(fill_method=None).to_parquet("out/returns.parquet")
    dates = px.index
    q = pd.Series(dates, index=dates).groupby(dates.to_period("Q")).first()
    decisions = [d for d in q if split_of(d.year) and dates.get_loc(d) + H <= len(dates)
                 and d >= mem["date"].min()]

    by_cik = {c: g.sort_values("fd") for c, g in fil.groupby("cik")}
    rows, counts = [], []
    for d in decisions:
        snap = mem[mem["date"] <= d].iloc[-1]
        members = {norm(t) for t in str(snap["tickers"]).split(",")}
        p = dates.get_loc(d)
        n_mem = n_filing = 0
        for r in uni.itertuples():
            if not (aliases[r.yf] & members):
                continue
            n_mem += 1
            g = by_cik.get(r.cik)
            if g is None or r.yf not in px:
                continue
            past = g[g["fd"] < d]
            if past.empty or (d - past["fd"].iloc[-1]).days > MAX_AGE:
                continue
            cur = past.iloc[-1]
            older = past[past["fd"] <= cur["fd"] - pd.Timedelta(days=MIN_PREV_GAP)]
            prev = older.iloc[-1] if len(older) else None
            hist = logvol(logret[r.yf].values[max(0, p - H):p])
            tgt = logvol(logret[r.yf].values[p:p + H])
            if np.isnan(hist) or np.isnan(tgt):
                continue
            n_filing += 1
            rows.append({"date": d, "ticker": r.yf, "cik": r.cik, "sector": r.sector,
                         "split": split_of(d.year), "target_logvol": tgt, "hist_logvol": hist,
                         "emb_cur": int(cur["emb_row"]),
                         "emb_prev": int(prev["emb_row"]) if prev is not None else -1,
                         "filing_age_days": (d - cur["fd"]).days,
                         **fundamentals_asof(ann, r.cik, d)})
        counts.append({"date": d, "members_in_universe": n_mem, "rows": n_filing})

    P = pd.DataFrame(rows).sort_values(["date", "ticker"]).reset_index(drop=True)
    for c in FUND_COLS:
        if c not in P:
            P[c] = np.nan
    P["has_prev"] = (P["emb_prev"] >= 0).astype(float)
    P.to_parquet("out/panel.parquet", index=False)
    pd.DataFrame(counts).to_csv("out/panel_counts.csv", index=False)
    s = P.groupby("split").agg(rows=("ticker", "size"), quarters=("date", "nunique"),
                               firms=("cik", "nunique"), has_prev=("has_prev", "mean"))
    s.to_csv("out/panel_summary.csv")
    print(s.round(3))
    print("fundamentals coverage:", P[FUND_COLS].notna().mean().round(2).to_dict())
    c = pd.DataFrame(counts)
    print("rows per quarter: min", c["rows"].min(), "median", int(c["rows"].median()), "max", c["rows"].max())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
