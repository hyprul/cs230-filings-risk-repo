"""Proof-of-concept panel from the uploaded 2025-2026 data (top-100 S&P 500, static universe)."""
import numpy as np, pandas as pd
ANN = np.sqrt(252); H = 63; MAX_AGE = 456
f = pd.read_parquet("filings.parquet")
E = np.load("embeddings.npy").astype(np.float32)
px = pd.read_parquet("prices.parquet"); px.index = pd.to_datetime(px.index).astype("datetime64[ns]")
uni = pd.read_csv("universe.csv")
f["emb_row"] = np.arange(len(f)); f["fd"] = pd.to_datetime(f.filing_date)
keep = (f.item_1A_words >= 200) & (f.item_7_words >= 200)
f = f[keep].sort_values(["cik", "fd"])
logret = np.log1p(px.pct_change(fill_method=None))
dates = px.index
q = pd.Series(dates, index=dates).groupby(dates.to_period("Q")).first()
decisions = [d for d in q if d >= pd.Timestamp("2025-04-01") and dates.get_loc(d) + H <= len(dates)]
def lv(x):
    x = x[~np.isnan(x)]
    return np.log(np.std(x, ddof=1) * ANN) if len(x) >= 50 else np.nan
rows = []
for d in decisions:
    p = dates.get_loc(d)
    for cik, g in f.groupby("cik"):
        past = g[g.fd < d]
        if past.empty or (d - past.fd.iloc[-1]).days > MAX_AGE: continue
        cur = past.iloc[-1]; prev = past.iloc[-2] if len(past) > 1 else None
        t = cur.yf_ticker
        if t not in px: continue
        hist, tgt = lv(logret[t].values[p - H:p]), lv(logret[t].values[p:p + H])
        if np.isnan(hist) or np.isnan(tgt): continue
        rows.append(dict(date=d, ticker=t, cik=cik, sector=uni.set_index("cik").sector.get(cik, "unknown"),
                         hist_logvol=hist, target_logvol=tgt, emb_cur=int(cur.emb_row),
                         emb_prev=int(prev.emb_row) if prev is not None else -1,
                         filing_age_days=(d - cur.fd).days))
P = pd.DataFrame(rows).sort_values(["date", "ticker"]).reset_index(drop=True)
P["has_prev"] = (P.emb_prev >= 0).astype(float)
for j, s in enumerate(["item_1A", "item_7"]):
    a = E[P.emb_cur, j]; b = E[np.where(P.emb_prev >= 0, P.emb_prev, P.emb_cur), j]
    P[f"cos_{s}"] = np.where(P.has_prev > 0, (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)), 1.0)
ds = sorted(P.date.unique()); P["split"] = np.where(P.date.isin(ds[:4]), "train", "val")
P.to_parquet("out/panel.parquet", index=False)
px.pct_change(fill_method=None).to_parquet("out/returns.parquet")
print(P.groupby(["date", "split"]).agg(rows=("ticker", "size"), has_prev=("has_prev", "mean"),
      age=("filing_age_days", "median"), vol=("target_logvol", lambda x: np.exp(x).median())).round(2))
print("total", len(P), "firms", P.cik.nunique(), "filings used", P.emb_cur.nunique(), "kept filings", len(f))
