"""Synthetic data in the exact cs230_full.zip format, with a planted signal, for testing only.
Volatility depends on a latent 'risk' that the filing embeddings reveal, including its change.
Numbers produced from this data are NOT results.

Usage: python tests/make_synthetic.py OUT_DIR
"""
import os, sys, json
import numpy as np, pandas as pd

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
N, D = 80, 768
tick = [f"T{i:02d}" for i in range(N)]; tick[0] = "META"; tick[1] = "BRK-B"
uni = pd.DataFrame({"ticker": [t.replace("-", ".") for t in tick], "name": tick, "cik": 1000 + np.arange(N),
                    "sector": rng.choice(["Information Technology", "Financials", "Health Care", "Energy"], N),
                    "sub_industry": "x", "yf_ticker": tick})
uni.to_csv(f"{out}/universe.csv", index=False)

# membership: META traded as FB before mid-2022; T05 joins the index in 2020
mem = []
for d in pd.date_range("2013-01-01", "2026-08-18", freq="MS"):
    ts = [("FB" if (t == "META" and d < pd.Timestamp("2022-06-09")) else t.replace("-", ".")) for t in tick]
    if d < pd.Timestamp("2020-03-01"):
        ts = [t for t in ts if t != "T05"]
    mem.append({"date": d.date(), "tickers": ",".join(ts)})
pd.DataFrame(mem).to_csv(f"{out}/membership.csv", index=False)

dates = pd.bdate_range("2013-06-03", "2026-11-27")
base = rng.normal(-1.5, 0.25, N)
W = rng.normal(0, 1, D) / np.sqrt(D)       # direction in embedding space that encodes risk
fil, E, risk_by = [], [], {}
for i in range(N):
    z = 0.0
    for y in range(2014, 2027):
        z = 0.5 * z + rng.normal(0, 0.6)
        fd = pd.Timestamp(f"{y}-02-01") + pd.Timedelta(days=int(rng.integers(0, 50)))
        if y == 2026 and i % 7 == 0:
            continue                          # some late filers
        e = rng.normal(0, 1, (2, D)).astype(np.float32)
        e[0] += (z * 3) * W * np.sqrt(D) / 4  # Risk Factors section carries the signal
        fil.append({"ticker": uni.ticker[i], "yf_ticker": tick[i], "cik": int(uni.cik[i]), "name": tick[i],
                    "sector": uni.sector[i], "filing_date": str(fd.date()), "period_of_report": f"{y-1}-12-31",
                    "accession_no": f"{i}-{y}", "extract_method": "library",
                    "item_1A_words": 9000, "item_7_words": 8000})
        E.append(e); risk_by[(i, fd)] = z
pd.DataFrame(fil).to_parquet(f"{out}/filings.parquet", index=False)
np.save(f"{out}/embeddings.npy", np.stack(E).astype(np.float16))

sig = np.tile(np.exp(base), (len(dates), 1))
for (i, fd), z in sorted(risk_by.items(), key=lambda kv: kv[0][1]):
    sig[dates >= fd, i] = np.exp(base[i] + 0.35 * z)
mkt = rng.normal(0.0004, 0.01, len(dates))
rets = mkt[:, None] + rng.normal(0, 1, (len(dates), N)) * sig / np.sqrt(252) + 0.0002
px = pd.DataFrame(100 * np.cumprod(1 + rets, 0), index=dates, columns=tick)
px["SPY"] = 100 * np.cumprod(1 + mkt)
px.index.name = "Date"
px.to_parquet(f"{out}/prices.parquet")

rows = []
for i in range(N):
    for y in range(2012, 2026):
        filed = f"{y + 1}-02-15"
        for item, tag, val in [("assets", "Assets", 1e10 * (1 + i / N)), ("equity", "StockholdersEquity", 4e9),
                               ("cash", "CashAndCashEquivalentsAtCarryingValue", 1e9),
                               ("long_term_debt", "LongTermDebt", 3e9 * (1 + base[i] + 1.5))]:
            rows.append({"cik": int(uni.cik[i]), "item": item, "tag": tag, "start": None, "end": f"{y}-12-31",
                         "filed": filed, "form": "10-K", "fp": "FY", "fy": y, "val": val})
        for item, tag, val in [("revenue", "Revenues", 3e9 * 1.05 ** (y - 2012)), ("net_income", "NetIncomeLoss", 3e8),
                               ("operating_income", "OperatingIncomeLoss", 5e8)]:
            rows.append({"cik": int(uni.cik[i]), "item": item, "tag": tag, "start": f"{y}-01-01", "end": f"{y}-12-31",
                         "filed": filed, "form": "10-K", "fp": "FY", "fy": y, "val": val})
            # quarterly value in a 10-K must be ignored (duration filter)
            rows.append({"cik": int(uni.cik[i]), "item": item, "tag": tag, "start": f"{y}-10-01", "end": f"{y}-12-31",
                         "filed": filed, "form": "10-K", "fp": "FY", "fy": y, "val": val / 4})
pd.DataFrame(rows).to_parquet(f"{out}/fundamentals_long.parquet", index=False)
json.dump({"synthetic": True}, open(f"{out}/manifest.json", "w"))
print("synthetic data written to", out)
