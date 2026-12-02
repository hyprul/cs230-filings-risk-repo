r"""CS230 proof of concept: 10-Ks filed in 2025 AND 2026 for the top 100 S&P 500 companies (run locally).

Two filings per company give each 2026 filing a "previous" filing (change features) and keep
2026 decisions supplied with fresh text.

Setup (once):
    python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install edgartools yfinance transformers torch pandas pyarrow lxml requests tqdm
Run:
    python get_poc_data.py
Output: cs230_poc_2025_2026.zip in the current folder -> upload it to Claude.

Uses an NVIDIA GPU or Apple Silicon (MPS) automatically if present, otherwise the CPU.
Safe to re-run: 10-Ks (./tenk_cache), the top-100 list and FinBERT vectors (./emb_cache) are
cached, so it resumes where it stopped. Reuses 2025 10-Ks from the earlier get_2025_data.py run.
Known proof-of-concept shortcut: top 100 by *today's* market cap and *today's* index list
(look-ahead / survivorship) -- say so in the milestone.
"""
import torch
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", DEVICE)

# ---- Settings -----------------------------------------------------------------------
SEC_IDENTITY = "Sean Huang donsean@stanford.edu"   # SEC requires a name + email
TOP_N = 100
FILING_YEARS = [2025, 2026]                        # 10-Ks *filed* in these calendar years
PRICE_START = "2024-09-01"                         # trailing volatility needs history before 2025
ENCODERS = ["yiyanghkust/finbert-pretrain", "ProsusAI/finbert"]   # first one that loads is used
CHUNK_TOKENS, MAX_CHUNKS = 510, 64   # set MAX_CHUNKS = 32 to roughly halve CPU time
OUT = "cs230_poc_2025_2026"; CACHE = "tenk_cache"; EMB_CACHE = "emb_cache"

import os, re, json, time, io, datetime as dt
import numpy as np, pandas as pd, requests
from tqdm.auto import tqdm
for d in (OUT, CACHE, EMB_CACHE):
    os.makedirs(d, exist_ok=True)

print('== 1. S&P 500 list, top 100 by market cap')
html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                    headers={"User-Agent": SEC_IDENTITY}, timeout=30).text
sp = pd.read_html(io.StringIO(html))[0]
sp = sp.rename(columns={"Symbol": "ticker", "Security": "name", "CIK": "cik",
                        "GICS Sector": "sector"})[["ticker", "name", "cik", "sector"]]
sp["yf_ticker"] = sp["ticker"].str.replace(".", "-", regex=False)   # BRK.B -> BRK-B for Yahoo
sp["cik"] = sp["cik"].astype(int)
print(len(sp), "companies in today's S&P 500")

import yfinance as yf
UNI = f"{OUT}/universe.csv"
OLD_UNI = "cs230_poc_2025/universe.csv"   # from the first run, if it got that far
if os.path.exists(UNI) or os.path.exists(OLD_UNI):
    top = pd.read_csv(UNI if os.path.exists(UNI) else OLD_UNI)
    print("Reusing saved top-100 list")
else:
    caps = {}
    for t in tqdm(sp["yf_ticker"], desc="market caps"):
        try:
            caps[t] = yf.Ticker(t).fast_info["marketCap"]
        except Exception:
            caps[t] = np.nan
    sp["market_cap"] = sp["yf_ticker"].map(caps)
    top = sp.dropna(subset=["market_cap"]).sort_values("market_cap", ascending=False)
    # Several companies have two share classes (GOOGL/GOOG, FOX/FOXA, NWS/NWSA): keep one per CIK.
    top = top.drop_duplicates("cik").head(TOP_N).reset_index(drop=True)
top.to_csv(f"{OUT}/universe.csv", index=False)
print(top[['ticker','name','market_cap']].head(10).to_string(index=False))

print('== 2. 2025 10-Ks')
from edgar import Company, set_identity
set_identity(SEC_IDENTITY)

def clean(t):
    return " ".join(str(t).split()) if t else ""

# Fallback when the library can't split items: take the longest span between the item
# heading and the next item heading (skips the short table-of-contents match).
PATTERNS = {
    "item_1A": (r"item\s*1a\.?\s*[\-\u2013\u2014:]?\s*risk\s+factors",
                r"item\s*1b\.?|item\s*1c\.?|item\s*2\.?\s*[\-\u2013\u2014:]?\s*properties"),
    "item_7":  (r"item\s*7\.?\s*[\-\u2013\u2014:]?\s*management[\u2019']?s\s+discussion",
                r"item\s*7a\.?|item\s*8\.?\s*[\-\u2013\u2014:]?\s*financial\s+statements"),
}
def regex_section(text, start_pat, end_pat):
    best = ""
    for m in re.finditer(start_pat, text, flags=re.I):
        e = re.search(end_pat, text[m.end():], flags=re.I)
        span = text[m.start(): m.end() + (e.start() if e else 200_000)]
        if len(span) > len(best):
            best = span
    return best

def get_sections(filing):
    out = {"item_1A": "", "item_7": ""}
    try:
        tenk = filing.obj()
        for key, attr, item in [("item_1A", "risk_factors", "Item 1A"),
                                ("item_7", "management_discussion", "Item 7")]:
            val = getattr(tenk, attr, None)
            if not val:
                try:
                    val = tenk[item]
                except Exception:
                    val = None
            out[key] = clean(val)
    except Exception as e:
        print("  obj() failed:", e)
    if min(len(out[k].split()) for k in out) < 200:          # library missed one: regex fallback
        text = clean(filing.text())
        for k, (s, e) in PATTERNS.items():
            if len(out[k].split()) < 200:
                out[k] = regex_section(text, s, e)
    return out

def load_cache(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:            # missing, or half-written when a previous run was interrupted
        return None

# The first script cached one file per company ({cik}.json, a 2025 filing): rename to the new scheme.
for _, r in top.iterrows():
    old, new = f"{CACHE}/{r.cik}.json", f"{CACHE}/{r.cik}_2025.json"
    row = load_cache(old) if os.path.exists(old) else None
    if row and str(row.get("filing_date", "")).startswith("2025") and not os.path.exists(new):
        os.replace(old, new)

rows, failures = [], []
for _, r in tqdm(top.iterrows(), total=len(top), desc="10-Ks"):
    todo = [y for y in FILING_YEARS if load_cache(f"{CACHE}/{r.cik}_{y}.json") is None]
    rows += [load_cache(f"{CACHE}/{r.cik}_{y}.json") for y in FILING_YEARS if y not in todo]
    if not todo:
        continue
    try:
        all_10k = [f for f in Company(int(r.cik)).get_filings(form="10-K")
                   if getattr(f, "form", "10-K") == "10-K"]       # originals only, no 10-K/A
        for y in todo:
            fy = sorted([f for f in all_10k if str(f.filing_date).startswith(str(y))],
                        key=lambda x: str(x.filing_date))
            if not fy:
                failures.append((r.ticker, f"no 10-K filed in {y}")); continue
            f = fy[0]                                             # earliest 10-K filed that year
            row = {"ticker": r.ticker, "yf_ticker": r.yf_ticker, "cik": int(r.cik), "name": r["name"],
                   "sector": r.sector, "filing_date": str(f.filing_date),
                   "period_of_report": str(getattr(f, "period_of_report", "")),
                   "accession_no": str(f.accession_no), **get_sections(f)}
            with open(f"{CACHE}/{r.cik}_{y}.json", "w") as fh:
                json.dump(row, fh)
            rows.append(row)
            time.sleep(0.15)   # SEC rate limit is 10 requests/second
    except Exception as e:
        failures.append((r.ticker, repr(e)[:200]))

filings = pd.DataFrame(rows).sort_values(["cik", "filing_date"]).reset_index(drop=True)
print(filings.groupby(filings["filing_date"].str[:4]).size().rename("filings per year").to_string())
for k in ["item_1A", "item_7"]:
    filings[f"{k}_words"] = filings[k].str.split().str.len()
print(f"{len(filings)} filings collected, {len(failures)} failures")
print(filings[["item_1A_words", "item_7_words"]].describe().round(0))
for t, why in failures:
    print('  FAILED', t, why)

short = filings[(filings.item_1A_words < 200) | (filings.item_7_words < 200)]
print(len(short), "filings with a short or missing section")
if len(short):
    print(short[["ticker", "filing_date", "item_1A_words", "item_7_words"]].to_string(index=False))
if len(short) > 10:
    print("WARNING: many short sections -- send this output to Claude before trusting the results.")

print('== 3. Daily prices')
px = yf.download(list(top["yf_ticker"]) + ["SPY"], start=PRICE_START,
                 auto_adjust=True, progress=False)["Close"]
px = px.sort_index()
print(px.shape, "from", px.index.min().date(), "to", px.index.max().date())
print("tickers with missing prices:", sorted(set(top.yf_ticker) - set(px.columns[px.notna().any()])))
px.to_parquet(f"{OUT}/prices.parquet")

print('== 4. FinBERT embeddings (slowest step on CPU)')
from transformers import AutoModel, AutoTokenizer
device = DEVICE
for enc_id in ENCODERS:
    try:
        tok = AutoTokenizer.from_pretrained(enc_id)
        model = AutoModel.from_pretrained(enc_id).to(device).eval()
        break
    except Exception as e:
        print("could not load", enc_id, e)
if device == "cuda":
    model = model.half()
print("encoder:", enc_id)

@torch.no_grad()
def embed(text, batch=32):
    ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"] if text else []
    if not ids:
        return np.full(model.config.hidden_size, np.nan, dtype=np.float32)
    chunks = [ids[i:i + CHUNK_TOKENS] for i in range(0, len(ids), CHUNK_TOKENS)]
    if len(chunks) > MAX_CHUNKS:
        keep = np.linspace(0, len(chunks) - 1, MAX_CHUNKS).round().astype(int)
        chunks = [chunks[i] for i in keep]
    vecs = []
    for i in range(0, len(chunks), batch):
        b = [[tok.cls_token_id] + c + [tok.sep_token_id] for c in chunks[i:i + batch]]
        L = max(map(len, b))
        x = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in b], device=device)
        m = (x != tok.pad_token_id).long()
        h = model(input_ids=x, attention_mask=m).last_hidden_state
        mf = m.unsqueeze(-1).to(h.dtype)
        vecs.append(((h * mf).sum(1) / mf.sum(1)).float().cpu())
    return torch.cat(vecs).mean(0).numpy()

def embed_filing(r):
    path = f"{EMB_CACHE}/{r.accession_no}_{MAX_CHUNKS}.npy"
    if os.path.exists(path):
        return np.load(path)
    v = np.stack([embed(r.item_1A), embed(r.item_7)]).astype(np.float16)
    np.save(path, v)
    return v

E = np.stack([embed_filing(r) for r in tqdm(filings.itertuples(), total=len(filings), desc="FinBERT")])
print("embeddings:", E.shape, "| NaN rows:", int(np.isnan(E[:, :, 0]).any(1).sum()))
np.save(f"{OUT}/embeddings.npy", E)

print('== 5. Package')
filings.to_parquet(f"{OUT}/filings.parquet", index=False)   # row i <-> embeddings[i]
json.dump({"created": dt.datetime.now().isoformat(timespec="seconds"), "encoder": enc_id,
           "filing_years": FILING_YEARS, "max_chunks": MAX_CHUNKS, "top_n": TOP_N, "n_filings": len(filings),
           "embedding_shape": list(E.shape), "sections": ["item_1A", "item_7"],
           "price_range": [str(px.index.min().date()), str(px.index.max().date())],
           "failures": failures}, open(f"{OUT}/manifest.json", "w"), indent=2)

import shutil
zip_path = shutil.make_archive("cs230_poc_2025_2026", "zip", OUT)
print(f"{zip_path}: {os.path.getsize(zip_path) / 1e6:.1f} MB")
print("Done. Upload", os.path.abspath(zip_path), "to Claude.")
