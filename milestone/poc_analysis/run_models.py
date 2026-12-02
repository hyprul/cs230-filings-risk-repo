"""Proof-of-concept models. Protocol: train = first 4 decision quarters, val = last 2 (never
used for any choice). Hyperparameters (ridge alpha, PCA size fixed, MLP epochs) are chosen on the
LAST training quarter (inner validation); final models are refit on all 4 training quarters."""
import os, sys
# Main project code (cs230-filings-risk/): accept it next to this folder or next to cs230-milestone/.
for _p in ("../..", "../cs230-filings-risk", "../../cs230-filings-risk"):
    if os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), _p, "src")):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), _p)); break
else:
    sys.exit("Can't find cs230-filings-risk/ -- put it next to poc_analysis/ or next to cs230-milestone/.")

import json, copy
import numpy as np, pandas as pd, torch
from src import config as C
from src.models import VolMLP
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.decomposition import PCA

P = pd.read_parquet("out/panel.parquet"); E = np.load("embeddings.npy").astype(np.float32)
y = P.target_logvol.values.astype(np.float32)
qs = sorted(P.date.unique())
tr = (P.split == "train").values; va = (P.split == "val").values
tr_in = P.date.isin(qs[:3]).values; iv = (P.date == qs[3]).values          # inner split
sectors = sorted(P.sector.unique())

def standardize(X, fit_mask):
    mu, sd = X[fit_mask].mean(0), X[fit_mask].std(0); sd[sd < 1e-8] = 1
    return (X - mu) / sd

hist = P[["hist_logvol"]].values
sect = (P.sector.to_numpy(dtype=object)[:, None] == np.array(sectors)[None]).astype(np.float32)
emb = E[P.emb_cur.values].reshape(len(P), -1)

def feats(kind, fit_mask, pca_k=None):
    blocks = [hist]
    if kind in ("sector", "text"): blocks.append(sect)
    if kind == "text":
        if pca_k:
            # PCA fit on the training filings only (one row per filing, no duplicates)
            rows = np.unique(P.emb_cur.values[fit_mask])
            Z = E[rows].reshape(len(rows), -1); mu, sd = Z.mean(0), Z.std(0) + 1e-6
            pca = PCA(pca_k, random_state=0).fit((Z - mu) / sd)
            blocks.append(pca.transform((emb - mu) / sd))
        else:
            blocks.append(emb)
    return standardize(np.concatenate(blocks, 1).astype(np.float32), fit_mask)

def mse(a, b): return float(np.mean((a - b) ** 2))

res, preds = {}, P[["date", "ticker", "cik", "split", "target_logvol", "hist_logvol"]].copy()
preds["hist_vol"] = P.hist_logvol.values
preds["ols_hist"] = LinearRegression().fit(hist[tr], y[tr]).predict(hist)

def ridge(kind, pca_k=None):
    Xi = feats(kind, tr_in, pca_k); best = None
    for a in np.logspace(-1, 5, 25):
        m = mse(Ridge(alpha=a).fit(Xi[tr_in], y[tr_in]).predict(Xi[iv]), y[iv])
        if best is None or m < best[0]: best = (m, a)
    X = feats(kind, tr, pca_k)
    return Ridge(alpha=best[1]).fit(X[tr], y[tr]).predict(X), best[1]

preds["ridge_sector"], a1 = ridge("sector")
preds["ridge_text"], a2 = ridge("text")
print("ridge alphas:", round(a1, 2), round(a2, 2))

def train_mlp(X, fit, mon, epochs, seed, hidden, dropout, wd, record=None):
    torch.manual_seed(seed); np.random.seed(seed)
    mu_y, sd_y = y[fit].mean(), y[fit].std()
    Xt, yt = torch.tensor(X), torch.tensor((y - mu_y) / sd_y)
    fi = torch.tensor(np.where(fit)[0])
    model = VolMLP(X.shape[1], hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    best = (np.inf, 0, None)
    for ep in range(epochs):
        model.train()
        for b in fi[torch.randperm(len(fi))].split(64):
            opt.zero_grad(); loss = ((model(Xt[b]) - yt[b]) ** 2).mean(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(Xt).numpy() * sd_y + mu_y
        if record is not None:
            record.append({"epoch": ep, "train_mse": mse(out[fit], y[fit]), "monitor_mse": mse(out[mon], y[mon])})
        m = mse(out[mon], y[mon]) if mon is not None else -ep   # no monitor: keep the final epoch
        if m < best[0]: best = (m, ep, out.copy())
    return best

MLPS = {"mlp_text_pca": dict(pca_k=32, hidden=[32], dropout=0.2, wd=1e-2),
        "mlp_text_full": dict(pca_k=None, hidden=[256, 64], dropout=0.2, wd=1e-4)}
curves = {}
for name, cfg in MLPS.items():
    seed_preds, best_eps = [], []
    for seed in range(5):
        Xi = feats("text", tr_in, cfg["pca_k"])
        rec = [] if seed == 0 else None
        _, ep_best, _ = train_mlp(Xi, tr_in, iv, 300, seed, cfg["hidden"], cfg["dropout"], cfg["wd"], rec)
        if rec: curves[name] = pd.DataFrame(rec)
        X = feats("text", tr, cfg["pca_k"])                       # refit on all train quarters
        _, _, out = train_mlp(X, tr, None, ep_best + 1, seed, cfg["hidden"], cfg["dropout"], cfg["wd"])
        seed_preds.append(out); best_eps.append(ep_best + 1)
    preds[name] = np.mean(seed_preds, 0)
    res[name + "_seed_val_mse"] = [mse(p[va], y[va]) for p in seed_preds]
    res[name + "_epochs"] = best_eps
    print(name, "epochs", best_eps, "seed val MSE", np.round(res[name + "_seed_val_mse"], 4))

# ---------------- metrics ----------------
MODELS = ["hist_vol", "ols_hist", "ridge_sector", "ridge_text", "mlp_text_pca", "mlp_text_full"]
rng = np.random.default_rng(0)
ciks_va = P.cik.values[va]; uc = np.unique(ciks_va)
idx_by = {c: np.where(ciks_va == c)[0] for c in uc}
rows = []
for m in MODELS:
    yh = preds[m].values
    r = dict(model=m, train_mse=mse(yh[tr], y[tr]), val_mse=mse(yh[va], y[va]),
             val_r2=1 - mse(yh[va], y[va]) / np.var(y[va]))
    if m != "ols_hist":   # firm-clustered bootstrap CI of MSE(model) - MSE(ols_hist) on val
        d = (yh[va] - y[va]) ** 2 - (preds["ols_hist"].values[va] - y[va]) ** 2
        bs = [d[np.concatenate([idx_by[c] for c in rng.choice(uc, len(uc))])].mean() for _ in range(4000)]
        r["d_vs_ols"], r["ci_lo"], r["ci_hi"] = d.mean(), *np.percentile(bs, [2.5, 97.5])
    if m.startswith("mlp"):
        r["seed_sd"] = float(np.std(res[m + "_seed_val_mse"]))
    rows.append(r)
met = pd.DataFrame(rows); met.to_csv("out/vol_metrics.csv", index=False)
preds.to_parquet("out/vol_predictions.parquet", index=False)
for k, v in curves.items(): v.to_csv(f"out/curve_{k}.csv", index=False)
json.dump({k: v for k, v in res.items()}, open("out/mlp_seeds.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(met.round(4).to_string(index=False))
