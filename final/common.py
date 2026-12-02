"""Shared helpers for the final experiments: data loading, feature blocks, metrics, MLP training."""
import os, sys, copy
import numpy as np, pandas as pd, torch
from sklearn.decomposition import PCA

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ("..", "../cs230-filings-risk", "../../cs230-filings-risk"):
    if os.path.isdir(os.path.join(HERE, _p, "src")):
        sys.path.insert(0, os.path.abspath(os.path.join(HERE, _p))); break
from src.models import VolMLP, SharpeNet, sharpe_loss          # noqa: E402

from build_panel import FUND_COLS                              # noqa: E402

SECTIONS = {"both": [0, 1], "1A": [0], "7": [1]}


def load(data_dir):
    P = pd.read_parquet("out/panel.parquet").sort_values(["date", "ticker"]).reset_index(drop=True)
    E = np.load(f"{data_dir}/embeddings.npy").astype(np.float32)
    return P, E


def masks(P):
    return {s: (P["split"] == s).values for s in ("train", "val", "test")}


class Features:
    """Builds standardized feature matrices; every statistic (mean/sd, PCA, clipping) is fitted on
    training rows only."""

    def __init__(self, P, E):
        self.P, self.E, self.tr = P, E, (P["split"] == "train").values
        self.sectors = sorted(P["sector"].astype(str).unique())
        self._cache = {}

    def _std(self, X):
        mu, sd = np.nanmean(X[self.tr], 0), np.nanstd(X[self.tr], 0)
        mu[~np.isfinite(mu)] = 0; sd[~np.isfinite(sd) | (sd < 1e-8)] = 1
        X = (X - mu) / sd
        X[~np.isfinite(X)] = 0
        return X.astype(np.float32)

    def hist(self):
        return self.P[["hist_logvol"]].values.astype(np.float32)

    def fund(self):
        F = self.P[FUND_COLS].values.astype(np.float64)
        lo, hi = np.nanpercentile(F[self.tr], 1, 0), np.nanpercentile(F[self.tr], 99, 0)
        F = np.clip(F, lo, hi)
        miss = np.isnan(F).astype(np.float32)
        sec = (self.P["sector"].astype(str).to_numpy(dtype=object)[:, None]
               == np.array(self.sectors)[None]).astype(np.float32)
        return np.concatenate([F, miss, sec], 1)

    def _pca(self, Z_rows, Z_all, k, key):
        """Fit PCA on training rows (unique filings for embeddings) and project all rows."""
        if key in self._cache:
            return self._cache[key]
        mu, sd = Z_rows.mean(0), Z_rows.std(0) + 1e-6
        pca = PCA(k, random_state=0).fit((Z_rows - mu) / sd)
        out = pca.transform((Z_all - mu) / sd).astype(np.float32)
        self._cache[key] = out
        return out

    def text(self, k=None, sections="both"):
        idx = SECTIONS[sections]
        cur = self.E[self.P["emb_cur"].values][:, idx].reshape(len(self.P), -1)
        if not k:
            return cur
        rows = np.unique(self.P["emb_cur"].values[self.tr])
        Z = self.E[rows][:, idx].reshape(len(rows), -1)
        return self._pca(Z, cur, k, ("text", k, sections))

    def change(self, k=None, sections="both"):
        idx = SECTIONS[sections]
        has = self.P["has_prev"].values[:, None].astype(np.float32)
        prev = np.where(self.P["emb_prev"].values >= 0, self.P["emb_prev"].values, self.P["emb_cur"].values)
        cur_e, prev_e = self.E[self.P["emb_cur"].values][:, idx], self.E[prev][:, idx]
        diff = (cur_e - prev_e).reshape(len(self.P), -1) * has
        cos = ((cur_e * prev_e).sum(-1) / (np.linalg.norm(cur_e, axis=-1) * np.linalg.norm(prev_e, axis=-1) + 1e-8))
        cos = np.where(has > 0, cos, 1.0)
        if k:
            sel = self.tr & (has[:, 0] > 0)
            diff = self._pca(diff[sel], diff, k, ("change", k, sections)) * has
        return np.concatenate([diff, cos, has], 1)

    def build(self, fund=True, text=False, change=False, k=None, sections="both"):
        blocks = [self.hist()]
        if fund:
            blocks.append(self.fund())
        if text:
            blocks.append(self.text(k, sections))
        if change:
            blocks.append(self.change(k, sections))
        return self._std(np.concatenate(blocks, 1))


def mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def train_mlp(X, y, fit, mon, hidden, dropout, wd, seed, lr=1e-3, epochs=150, patience=15,
              batch=256, record=False):
    """AdamW + early stopping on the monitor rows. Target standardized with fit-row stats.
    Returns (predictions for all rows at the best epoch, best epoch, history)."""
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = float(y[fit].mean()), float(y[fit].std())
    Xt, yt = torch.tensor(X), torch.tensor(((y - mu) / sd).astype(np.float32))
    fi = torch.tensor(np.where(fit)[0])
    model = VolMLP(X.shape[1], hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        for b in fi[torch.randperm(len(fi))].split(batch):
            opt.zero_grad()
            loss = ((model(Xt[b]) - yt[b]) ** 2).mean()
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(Xt).numpy() * sd + mu
        m = mse(out[mon], y[mon])
        if record:
            hist.append({"epoch": ep, "train_mse": mse(out[fit], y[fit]), "val_mse": m})
        if m < best - 1e-6:
            best, best_state, best_out, bad = m, copy.deepcopy(model.state_dict()), out.copy(), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_out, ep - bad, hist


def cluster_bootstrap_ci(err_a, err_b, clusters, n=4000, seed=0):
    """Mean of (err_a - err_b) with a 95% CI, resampling clusters (companies)."""
    rng = np.random.default_rng(seed)
    d = err_a - err_b
    uc = np.unique(clusters)
    idx = {c: np.where(clusters == c)[0] for c in uc}
    sums = np.array([d[idx[c]].sum() for c in uc]); cnt = np.array([len(idx[c]) for c in uc])
    bs = []
    for _ in range(n):
        s = rng.integers(0, len(uc), len(uc))
        bs.append(sums[s].sum() / cnt[s].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)
