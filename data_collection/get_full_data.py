r"""CS230 full run: 10-Ks filed 2014-2026 for the current S&P 500, plus prices, XBRL financials,
historical index membership, and FinBERT embeddings.

Put this file in the same folder as get_poc_data.py (it reuses that run's venv and caches).

    source .venv/bin/activate
    python get_full_data.py --test            # 5 companies, ~3 min: check everything works first
    caffeinate -i python get_full_data.py     # full run; caffeinate keeps the Mac awake (hours)

Stages run in order and each one resumes where it stopped (Ctrl+C is safe, just rerun):
    1 universe      current S&P 500 list (Wikipedia)                  -> universe.csv
    2 membership    historical constituents (github.com/fja05680/sp500) -> membership.csv
    3 filings       every original 10-K filed 2014-2026, Items 1A + 7  -> tenk_full/  (the slow part)
    4 prices        daily adjusted closes from mid-2013 (yfinance)      -> prices.parquet
    5 fundamentals  SEC XBRL company facts, annual 10-K values          -> fundamentals_long.parquet
    6 embed         FinBERT, one 768-d vector per section per filing    -> emb_cache/
    7 package       cs230_full.zip (no raw text, ~25 MB)  -> upload to Claude

Run one stage with --stage NAME (e.g. --stage filings). --workers sets parallel SEC downloads
(default 3; use 1 if you see many 429 / "Too Many Requests" errors).
"""
import argparse, datetime as dt, io, json, os, re, shutil, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np, pandas as pd, requests
from tqdm.auto import tqdm

# ---- Settings -------------------------------------------------------------------------------
SEC_IDENTITY = "Sean Huang donsean@stanford.edu"   # SEC requires a name + email
FIRST_YEAR, LAST_YEAR = 2014, 2026                 # calendar years the 10-K was *filed*
PRICE_START = "2013-06-01"                         # trailing volatility needs history before 2015
ENCODER = "yiyanghkust/finbert-pretrain"           # FinBERT pretrained on 10-K/10-Q (Huang et al.)
CHUNK_TOKENS, MAX_CHUNKS = 510, 64                 # same as the proof of concept
OUT = "cs230_full"                                 # outputs that get zipped
TEXT_DIR = "tenk_full"                             # one JSON per filing (with text; stays on laptop)
EMB_CACHE = "emb_cache"                            # shared with get_poc_data.py
OLD_CACHE = "tenk_cache"                           # proof-of-concept cache, reused
HEADERS = {"User-Agent": SEC_IDENTITY}
STAGES = ["universe", "membership", "filings", "prices", "fundamentals", "embed", "package"]


def say(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:          # missing, or half-written when a run was interrupted
        return None


def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)      # atomic: a Ctrl+C never leaves a half-written file behind


# ---- 1. universe ------------------------------------------------------------------------------
def stage_universe(a):
    path = f"{OUT}/universe.csv"
    if os.path.exists(path):
        say(f"universe: reusing {path}"); return
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers=HEADERS, timeout=30).text
    sp = pd.read_html(io.StringIO(html))[0]
    sp = sp.rename(columns={"Symbol": "ticker", "Security": "name", "CIK": "cik",
                            "GICS Sector": "sector", "GICS Sub-Industry": "sub_industry"})
    sp = sp[["ticker", "name", "cik", "sector", "sub_industry"]]
    sp["cik"] = sp["cik"].astype(int)
    sp["yf_ticker"] = sp["ticker"].str.replace(".", "-", regex=False)   # BRK.B -> BRK-B
    sp = sp.drop_duplicates("cik").reset_index(drop=True)              # GOOGL/GOOG etc.
    sp.to_csv(path, index=False)
    say(f"universe: {len(sp)} companies")


def universe(a):
    u = pd.read_csv(f"{OUT}/universe.csv")
    return u.head(5) if a.test else u


# ---- 2. historical membership -------------------------------------------------------------------
def stage_membership(a):
    path = f"{OUT}/membership.csv"
    if os.path.exists(path):
        say(f"membership: reusing {path}"); return
    # Collect candidate CSVs (columns: date, tickers) from two public repos and keep the one that
    # reaches furthest into the present. Any single source failing is fine.
    urls = []
    try:   # fja05680/sp500: root folder, any "S&P 500 Historical Components ... .csv"
        listing = requests.get("https://api.github.com/repos/fja05680/sp500/contents",
                               headers=HEADERS, timeout=30).json()
        urls += [f["download_url"] for f in listing if isinstance(f, dict)
                 and f.get("name", "").startswith("S&P 500 Historical Components")
                 and f["name"].endswith(".csv")]
    except Exception as e:
        say(f"membership: fja05680 listing failed ({e!r})")
    for branch in ("main", "master"):
        urls.append(f"https://raw.githubusercontent.com/hanshof/sp500_constituents/{branch}/"
                    "sp_500_historical_components.csv")
    best = None
    for url in urls:
        try:
            r = requests.get(url, timeout=60); r.raise_for_status()
            m = pd.read_csv(io.BytesIO(r.content))
            if not {"date", "tickers"} <= set(m.columns):
                continue
            end = str(pd.to_datetime(m["date"]).max().date())
            say(f"membership: candidate ends {end}: {url.rsplit('/', 1)[-1]}")
            if best is None or end > best[0]:
                best = (end, r.content, url, m)
        except Exception:
            continue
    if best is None:
        say(f"membership: FAILED -- not fatal. Download a historical S&P 500 components CSV "
            f"(columns date,tickers) and save it as {path}.")
        return
    with open(path, "wb") as fh:
        fh.write(best[1])
    say(f"membership: using {best[2]} -> {len(best[3])} snapshots, "
        f"{best[3]['date'].min()} to {best[0]}")
    if best[0] < "2025-01-01":
        say("membership: WARNING -- list ends before 2025; tell Claude (not fatal, the download can continue).")


# ---- 3. filings ---------------------------------------------------------------------------------
PATTERNS = {
    "item_1A": (r"item\s*1a\.?\s*[\-–—:]?\s*risk\s+factors",
                r"item\s*1b\.?|item\s*1c\.?|item\s*2\.?\s*[\-–—:]?\s*properties"),
    "item_7":  (r"item\s*7\.?\s*[\-–—:]?\s*management[’']?s\s+discussion",
                r"item\s*7a\.?|item\s*8\.?\s*[\-–—:]?\s*financial\s+statements"),
}


def clean(t):
    return " ".join(str(t).split()) if t else ""


def regex_section(text, start_pat, end_pat):
    """Longest span between an item heading and the next one (skips the table of contents)."""
    best = ""
    for m in re.finditer(start_pat, text, flags=re.I):
        e = re.search(end_pat, text[m.end():], flags=re.I)
        span = text[m.start(): m.end() + (e.start() if e else 200_000)]
        if len(span) > len(best):
            best = span
    return best


def get_sections(filing):
    out = {"item_1A": "", "item_7": ""}
    method = "library"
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
    except Exception:
        pass
    if min(len(out[k].split()) for k in out) < 200:       # library missed one: regex fallback
        method = "regex"
        try:
            text = clean(filing.text())
        except Exception:
            text = ""
        for k, (s, e) in PATTERNS.items():
            if len(out[k].split()) < 200:
                out[k] = regex_section(text, s, e)
    out["extract_method"] = method
    return out


def migrate_poc_cache():
    """Copy filings already extracted by get_poc_data.py ({cik}_{year}.json) into the new cache."""
    if not os.path.isdir(OLD_CACHE):
        return 0
    n = 0
    for fn in os.listdir(OLD_CACHE):
        row = load_json(os.path.join(OLD_CACHE, fn))
        if not row or not row.get("accession_no"):
            continue
        dst = f"{TEXT_DIR}/{row['cik']}_{row['accession_no']}.json"
        if not os.path.exists(dst):
            row.setdefault("extract_method", "poc")
            save_json(row, dst); n += 1
    return n


def process_company(r):
    """Download and extract every original 10-K filed FIRST_YEAR..LAST_YEAR for one company.
    Writes one JSON per filing and, when all are done, a {cik}_done.json marker."""
    from edgar import Company
    done = f"{TEXT_DIR}/{r.cik}_done.json"
    if load_json(done) is not None:
        return r.ticker, 0, []
    errs, new = [], 0
    filings = [f for f in Company(int(r.cik)).get_filings(form="10-K")
               if getattr(f, "form", "10-K") == "10-K"
               and FIRST_YEAR <= int(str(f.filing_date)[:4]) <= LAST_YEAR]
    seen = set()
    for f in filings:
        acc = str(f.accession_no)
        if acc in seen:
            continue
        seen.add(acc)
        path = f"{TEXT_DIR}/{r.cik}_{acc}.json"
        if load_json(path) is not None:
            continue
        try:
            row = {"ticker": r.ticker, "yf_ticker": r.yf_ticker, "cik": int(r.cik), "name": r["name"],
                   "sector": r.sector, "filing_date": str(f.filing_date),
                   "period_of_report": str(getattr(f, "period_of_report", "")),
                   "accession_no": acc, **get_sections(f)}
            save_json(row, path); new += 1
        except Exception as e:
            errs.append(f"{acc}: {e!r}"[:200])
        time.sleep(0.1)
    if not seen:
        errs.append("no 10-K filings found in range")        # not marked done: a rerun retries
    if not errs:
        save_json({"n_filings": len(seen), "at": dt.datetime.now().isoformat()}, done)
    return r.ticker, new, errs


def stage_filings(a):
    from edgar import set_identity
    set_identity(SEC_IDENTITY)
    os.makedirs(TEXT_DIR, exist_ok=True)
    n = migrate_poc_cache()
    if n:
        say(f"filings: reused {n} filings from the proof-of-concept run")
    u = universe(a)
    todo = [r for _, r in u.iterrows() if load_json(f"{TEXT_DIR}/{r.cik}_done.json") is None]
    say(f"filings: {len(u) - len(todo)} companies already done, {len(todo)} to go "
        f"({a.workers} parallel downloads)")
    failures = {}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(process_company, r): r.ticker for r in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="companies"):
            t = futs[fut]
            try:
                _, new, errs = fut.result()
            except Exception as e:
                errs = [repr(e)[:200]]
            if errs:
                failures[t] = errs
    save_json(failures, f"{OUT}/filing_failures.json")
    summarize_filings(a, failures)


def load_filing_meta(a):
    ciks = set(universe(a)["cik"])
    rows = []
    for fn in os.listdir(TEXT_DIR):
        if fn.endswith("_done.json") or not fn.endswith(".json"):
            continue
        row = load_json(os.path.join(TEXT_DIR, fn))
        if not row or int(row["cik"]) not in ciks:
            continue
        row["item_1A_words"] = len((row.pop("item_1A", "") or "").split())   # drop the text: keeps
        row["item_7_words"] = len((row.pop("item_7", "") or "").split())     # memory small
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values(["cik", "filing_date"]).reset_index(drop=True) if len(df) else df


def summarize_filings(a, failures):
    df = load_filing_meta(a)
    if df.empty:
        say("filings: nothing collected yet"); return
    df["year"] = df["filing_date"].str[:4]
    df["ok"] = (df.item_1A_words >= 200) & (df.item_7_words >= 200)
    s = df.groupby("year").agg(filings=("ok", "size"), usable=("ok", "sum"),
                               med_1A=("item_1A_words", "median"), med_7=("item_7_words", "median"))
    say(f"filings: {len(df)} collected from {df.cik.nunique()} companies; "
        f"{int(df.ok.sum())} usable (both sections >= 200 words)")
    print(s.astype(int).to_string())
    print(f"{len(failures)} companies with errors (details in {OUT}/filing_failures.json)")
    for t, errs in list(failures.items())[:15]:
        print("  ", t, errs[0])
    bad = s[(s.usable / s.filings) < 0.8]
    if len(bad):
        print("WARNING: under 80% usable in years", ", ".join(bad.index),
              "-- send this output to Claude before relying on those years.")


# ---- 4. prices ----------------------------------------------------------------------------------
def stage_prices(a):
    path = f"{OUT}/prices.parquet"
    if os.path.exists(path) and not a.test:
        say(f"prices: reusing {path}"); return
    import yfinance as yf
    tickers = list(universe(a)["yf_ticker"]) + ["SPY"]
    frames = []
    for i in tqdm(range(0, len(tickers), 100), desc="price batches"):
        px = yf.download(tickers[i:i + 100], start=PRICE_START, auto_adjust=True,
                         progress=False, threads=True)["Close"]
        frames.append(px if isinstance(px, pd.DataFrame) else px.to_frame(tickers[i]))
    px = pd.concat(frames, axis=1).sort_index()
    px = px.loc[:, ~px.columns.duplicated()]
    px.to_parquet(path)
    missing = sorted(set(tickers) - set(px.columns[px.notna().any()]))
    say(f"prices: {px.shape[0]} days x {px.shape[1]} tickers, {px.index.min().date()} to "
        f"{px.index.max().date()}; missing: {missing}")


# ---- 5. fundamentals ----------------------------------------------------------------------------
# Raw annual values from 10-K filings, each with the date it was filed (no look-ahead later).
# Several XBRL tags per concept because companies label the same item differently.
TAGS = {
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax",
                "RevenuesNetOfInterestExpense", "InterestAndDividendIncomeOperating"],
    "long_term_debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "operating_income": ["OperatingIncomeLoss"],
}
_lock = threading.Lock()
_last = [0.0]


def sec_get(url):
    with _lock:                                  # global 8 requests/second cap
        wait = 0.125 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()


def facts_rows(cik):
    facts = sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json")["facts"]
    rows = []
    for item, tags in TAGS.items():
        for tag in tags:
            node = facts.get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD")
            for v in node or []:
                if v.get("form") in ("10-K", "10-K/A"):
                    rows.append({"cik": cik, "item": item, "tag": tag, "start": v.get("start"),
                                 "end": v.get("end"), "filed": v.get("filed"), "form": v.get("form"),
                                 "fp": v.get("fp"), "fy": v.get("fy"), "val": v.get("val")})
    # Share counts (for market cap): cover-page count first, then balance-sheet / weighted average.
    share_tags = [("dei", "EntityCommonStockSharesOutstanding"),
                  ("us-gaap", "CommonStockSharesOutstanding"),
                  ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic")]
    for ns, tag in share_tags:
        for v in facts.get(ns, {}).get(tag, {}).get("units", {}).get("shares", []):
            if v.get("form") in ("10-K", "10-K/A", "10-Q"):
                rows.append({"cik": cik, "item": "shares", "tag": tag, "start": v.get("start"),
                             "end": v.get("end"), "filed": v.get("filed"), "form": v.get("form"),
                             "fp": v.get("fp"), "fy": v.get("fy"), "val": v.get("val")})
    return rows


def stage_fundamentals(a):
    path = f"{OUT}/fundamentals_long.parquet"
    if os.path.exists(path) and not a.test:
        say(f"fundamentals: reusing {path}"); return
    rows, failed = [], []
    for _, r in tqdm(list(universe(a).iterrows()), desc="XBRL company facts"):
        try:
            rows += facts_rows(r.cik)
        except Exception as e:
            failed.append((r.ticker, repr(e)[:120]))
    df = pd.DataFrame(rows)
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    df.to_parquet(path, index=False)
    cov = df[df["form"] == "10-K"].groupby("item")["cik"].nunique()
    say(f"fundamentals: {len(df)} values; companies covered per item:\n{cov.to_string()}")
    if failed:
        print("failed:", failed[:10])


# ---- 6. embeddings ------------------------------------------------------------------------------
def stage_embed(a):
    import torch
    from transformers import BertModel, BertTokenizerFast
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = BertTokenizerFast.from_pretrained(ENCODER)
    model = BertModel.from_pretrained(ENCODER).to(device).eval()
    if device == "cuda":
        model = model.half()
    for p in model.parameters():
        p.requires_grad_(False)
    os.makedirs(EMB_CACHE, exist_ok=True)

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

    df = load_filing_meta(a)
    df = df[(df.item_1A_words >= 200) & (df.item_7_words >= 200)]
    todo = [r for r in df.itertuples() if not os.path.exists(f"{EMB_CACHE}/{r.accession_no}_{MAX_CHUNKS}.npy")]
    say(f"embed: {len(df) - len(todo)} cached, {len(todo)} to encode on {device} with {ENCODER}")
    for r in tqdm(todo, desc="FinBERT"):
        row = load_json(f"{TEXT_DIR}/{r.cik}_{r.accession_no}.json")
        v = np.stack([embed(row["item_1A"]), embed(row["item_7"])]).astype(np.float16)
        np.save(f"{EMB_CACHE}/{r.accession_no}_{MAX_CHUNKS}.npy", v)


# ---- 7. package ---------------------------------------------------------------------------------
def stage_package(a):
    df = load_filing_meta(a)
    df = df[(df.item_1A_words >= 200) & (df.item_7_words >= 200)].reset_index(drop=True)
    have = [os.path.exists(f"{EMB_CACHE}/{acc}_{MAX_CHUNKS}.npy") for acc in df.accession_no]
    if not all(have):
        say(f"package: {len(have) - sum(have)} filings not embedded yet -- run --stage embed first")
        df = df[have].reset_index(drop=True)
    E = np.stack([np.load(f"{EMB_CACHE}/{acc}_{MAX_CHUNKS}.npy") for acc in df.accession_no])
    np.save(f"{OUT}/embeddings.npy", E)
    meta = df
    meta.to_parquet(f"{OUT}/filings.parquet", index=False)        # row i <-> embeddings[i]
    manifest = {"created": dt.datetime.now().isoformat(timespec="seconds"), "encoder": ENCODER,
                "years_filed": [FIRST_YEAR, LAST_YEAR], "max_chunks": MAX_CHUNKS, "test": a.test,
                "n_filings": len(meta), "n_companies": int(meta.cik.nunique()),
                "embedding_shape": list(E.shape), "sections": ["item_1A", "item_7"],
                "filings_per_year": meta.filing_date.str[:4].value_counts().sort_index().to_dict()}
    save_json(manifest, f"{OUT}/manifest.json")
    name = "cs230_full_TEST" if a.test else "cs230_full"
    zp = shutil.make_archive(name, "zip", OUT)
    say(f"package: {zp} ({os.path.getsize(zp) / 1e6:.1f} MB) -- {len(meta)} filings, "
        f"{meta.cik.nunique()} companies. Upload it to Claude.")


# ---- main ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES + ["all"], default="all")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--test", action="store_true", help="5 companies only, to check the setup")
    a = ap.parse_args()
    global OUT
    if a.test:
        OUT = "cs230_full_test"
    os.makedirs(OUT, exist_ok=True)
    if a.test and not os.path.exists(f"{OUT}/universe.csv") and os.path.exists("cs230_full/universe.csv"):
        shutil.copy("cs230_full/universe.csv", f"{OUT}/universe.csv")
    stages = STAGES if a.stage == "all" else [a.stage]
    t0 = time.time()
    for s in stages:
        say(f"== {s}")
        globals()[f"stage_{s}"](a)
    say(f"done in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
