"""Stretch model: end-to-end portfolio network trained on the negative Sharpe ratio, with
KL(w || inverse-vol reference) and an L1 turnover penalty. beta is chosen on the validation years.

Each quarter is one training example: the network scores every company in the index that
quarter, a softmax gives long-only weights, and the loss is the negative Sharpe ratio of the
portfolio's daily returns over the following quarter (+ penalties).

Usage:  python run_sharpe.py DATA_DIR [--quick]
Outputs (out/): sharpe_sweep.csv, sharpe_weights.parquet, sharpe_curve.csv
"""
import argparse, copy, json
import numpy as np, pandas as pd, torch
from common import Features, load, SharpeNet, sharpe_loss
from src.step6_backtest import quarter_windows

ap = argparse.ArgumentParser()
ap.add_argument("data_dir"); ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
P, E = load(a.data_dir)
X = Features(P, E).build(fund=True, text=True, change=True, k=32)
R = pd.read_parquet("out/returns.parquet")
pr = pd.read_parquet("out/vol_predictions.parquet").sort_values(["date", "ticker"]).reset_index(drop=True)
assert (pr["ticker"].values == P["ticker"].values).all()
ref_col = "mlp_text_change"
wins = quarter_windows(R, sorted(P["date"].unique()))

quarters = []
for d, g in P.groupby("date"):
    idx = g.index.values
    inv = 1.0 / np.exp(pr.loc[idx, ref_col].values)
    quarters.append(dict(date=d, split=g["split"].iloc[0], tickers=g["ticker"].values,
                         X=torch.tensor(X[idx]),
                         R=torch.tensor(wins[d].reindex(columns=g["ticker"].values).fillna(0.0).values,
                                        dtype=torch.float32),
                         w_ref=torch.tensor(inv / inv.sum(), dtype=torch.float32)))
Q = {s: [q for q in quarters if q["split"] == s] for s in ("train", "val", "test")}


def run(model, opt, qs, beta, lam, train):
    model.train(train)
    prev_w, prev_t, sharpes, weights = None, None, [], []
    for q in qs:                                     # chronological order (turnover penalty)
        with torch.set_grad_enabled(train):
            w = model(q["X"])
            w_prev = None
            if prev_w is not None:
                m = dict(zip(prev_t, prev_w.detach().numpy()))
                w_prev = torch.tensor([m.get(t, 0.0) for t in q["tickers"]], dtype=torch.float32)
            loss, Rd = sharpe_loss(w, q["R"], q["w_ref"], w_prev, beta=beta, lam=lam)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        sharpes.append((Rd.mean() / (Rd.std() + 1e-6)).item() * np.sqrt(252))
        weights.append(w.detach().numpy())
        prev_w, prev_t = w, q["tickers"]
    return float(np.mean(sharpes)), weights


def fit(beta, seed, lam=0.01, epochs=60, patience=10, record=False):
    torch.manual_seed(seed)
    model = SharpeNet(X.shape[1], hidden=[64], dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best, state, bad, hist = -np.inf, None, 0, []
    for ep in range(epochs):
        tr_s, _ = run(model, opt, Q["train"], beta, lam, True)
        va_s, _ = run(model, opt, Q["val"], beta, lam, False)
        hist.append({"epoch": ep, "train_sharpe": tr_s, "val_sharpe": va_s})
        if va_s > best + 1e-4:
            best, state, bad = va_s, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model, best, hist


betas = [0.0, 0.1, 1.0] if a.quick else [0.0, 0.01, 0.1, 1.0, 10.0]
seeds = 2 if a.quick else 3
rows, models = [], {}
for beta in betas:
    ms = [fit(beta, s) for s in range(seeds)]
    models[beta] = ms
    rows.append({"beta": beta, "val_sharpe_mean": float(np.mean([m[1] for m in ms])),
                 "val_sharpe_sd": float(np.std([m[1] for m in ms]))})
    print(f"beta={beta}: mean val-quarter Sharpe {rows[-1]['val_sharpe_mean']:.3f} "
          f"+/- {rows[-1]['val_sharpe_sd']:.3f}", flush=True)
sw = pd.DataFrame(rows); sw.to_csv("out/sharpe_sweep.csv", index=False)
best_beta = float(sw.sort_values("val_sharpe_mean").iloc[-1]["beta"])
pd.DataFrame(models[best_beta][0][2]).to_csv("out/sharpe_curve.csv", index=False)

out = []
for q in Q["val"] + Q["test"]:                       # average the seeds' weights, renormalize
    with torch.no_grad():
        w = np.mean([m[0].eval()(q["X"]).numpy() for m in models[best_beta]], 0)
    w = w / w.sum()
    out += [{"date": q["date"], "ticker": t, "weight": float(x)} for t, x in zip(q["tickers"], w)]
pd.DataFrame(out).to_parquet("out/sharpe_weights.parquet", index=False)
json.dump({"best_beta": best_beta}, open("out/sharpe_selected.json", "w"))
print("selected beta:", best_beta)
