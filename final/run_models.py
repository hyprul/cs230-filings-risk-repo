"""Volatility forecasting: baselines, hyperparameter sweep (validation years only), final models
with 5 seeds, section ablation, and test-set metrics.

Protocol: every choice (ridge penalty, MLP architecture/regularization/PCA size, early-stopping
epoch) is made on the validation years 2021-2022. The test years 2023-2026 are only scored.

Usage:  python run_models.py DATA_DIR [--quick]
Outputs (out/): sweep.csv, selected.json, vol_predictions.parquet, vol_metrics.csv,
                vol_by_year.csv, ablation.csv, curve_best.csv
"""
import argparse, itertools, json, time
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from common import Features, load, masks, mse, train_mlp, cluster_bootstrap_ci

ap = argparse.ArgumentParser()
ap.add_argument("data_dir"); ap.add_argument("--quick", action="store_true")
ap.add_argument("--seeds", type=int, default=5)
a = ap.parse_args()
t0 = time.time()
P, E = load(a.data_dir)
M = masks(P); tr, va, te = M["train"], M["val"], M["test"]
y = P["target_logvol"].values.astype(np.float32)
F = Features(P, E)
preds = P[["date", "ticker", "cik", "split", "target_logvol", "hist_logvol"]].copy()
log = lambda s: print(f"[{(time.time() - t0) / 60:5.1f} min] {s}", flush=True)

# ---- baselines -------------------------------------------------------------------------------
preds["hist_vol"] = P["hist_logvol"].values
Xh = F.build(fund=False)
preds["ols_hist"] = LinearRegression().fit(Xh[tr], y[tr]).predict(Xh)


def ridge(X):
    best = None
    for alpha in np.logspace(-2, 5, 22):
        m = Ridge(alpha=alpha).fit(X[tr], y[tr])
        v = mse(m.predict(X[va]), y[va])
        if best is None or v < best[0]:
            best = (v, alpha, m)
    return best[2].predict(X), float(best[1])


selected = {}
ridge_specs = {"ridge_fund": dict(fund=True), "ridge_text": dict(text=True, k=256),
               "ridge_text_change": dict(text=True, change=True, k=256)}
for name, spec in ridge_specs.items():
    preds[name], alpha = ridge(F.build(**spec))
    selected[name] = {**spec, "alpha": alpha}
    log(f"{name}: alpha={alpha:.3g}")

# ---- MLP sweep on validation -------------------------------------------------------------------
FAMILIES = {"mlp_fund": dict(fund=True), "mlp_text": dict(fund=True, text=True),
            "mlp_text_change": dict(fund=True, text=True, change=True)}
grid = dict(k=[32, 128, None], hidden=[[64], [256, 64]], dropout=[0.1, 0.3], wd=[1e-4, 1e-2])
if a.quick:
    grid = dict(k=[32, None], hidden=[[64]], dropout=[0.2], wd=[1e-3])
sweep = []
for fam, spec in FAMILIES.items():
    ks = [None] if fam == "mlp_fund" else grid["k"]
    for k, h, dr, wd in itertools.product(ks, grid["hidden"], grid["dropout"], grid["wd"]):
        X = F.build(**spec, k=k)
        out, ep, _ = train_mlp(X, y, tr, va, h, dr, wd, seed=0)
        sweep.append({"family": fam, "pca_k": k or 0, "hidden": str(h), "dropout": dr, "wd": wd,
                      "best_epoch": ep, "n_features": X.shape[1],
                      "train_mse": mse(out[tr], y[tr]), "val_mse": mse(out[va], y[va])})
    best = min((r for r in sweep if r["family"] == fam), key=lambda r: r["val_mse"])
    log(f"{fam}: best val MSE {best['val_mse']:.4f} with k={best['pca_k']} hidden={best['hidden']} "
        f"dropout={best['dropout']} wd={best['wd']}")
sweep = pd.DataFrame(sweep); sweep.to_csv("out/sweep.csv", index=False)

# ---- final models: best config per family, averaged over seeds ---------------------------------
seed_scores = {}
for fam, spec in FAMILIES.items():
    b = sweep[sweep.family == fam].sort_values("val_mse").iloc[0]
    cfg = dict(k=int(b.pca_k) or None, hidden=json.loads(b.hidden), dropout=float(b.dropout), wd=float(b.wd))
    X = F.build(**spec, k=cfg["k"])
    outs = []
    for s in range(a.seeds):
        out, _, hist = train_mlp(X, y, tr, va, cfg["hidden"], cfg["dropout"], cfg["wd"], seed=s,
                                 record=(s == 0 and fam == "mlp_text_change"))
        outs.append(out)
        if hist:
            pd.DataFrame(hist).to_csv("out/curve_best.csv", index=False)
    preds[fam] = np.mean(outs, 0)
    seed_scores[fam] = {sp: [mse(o[M[sp]], y[M[sp]]) for o in outs] for sp in ("val", "test")}
    selected[fam] = {**spec, **cfg}
    log(f"{fam}: {a.seeds} seeds, val {np.mean(seed_scores[fam]['val']):.4f} "
        f"+/- {np.std(seed_scores[fam]['val']):.4f}")

# ---- section ablation (best text+change config) -----------------------------------------------
abl = []
cfg = selected["mlp_text_change"]
for sec in ("1A", "7", "both"):
    X = F.build(fund=True, text=True, change=True, k=cfg["k"], sections=sec)
    outs = [train_mlp(X, y, tr, va, cfg["hidden"], cfg["dropout"], cfg["wd"], seed=s)[0]
            for s in range(min(3, a.seeds))]
    o = np.mean(outs, 0)
    abl.append({"sections": sec, "val_mse": mse(o[va], y[va]), "test_mse": mse(o[te], y[te])})
pd.DataFrame(abl).to_csv("out/ablation.csv", index=False)
log("ablation: " + ", ".join(f"{r['sections']} val {r['val_mse']:.4f}" for r in abl))

# ---- metrics ----------------------------------------------------------------------------------
MODELS = ["hist_vol", "ols_hist", "ridge_fund", "mlp_fund", "ridge_text", "ridge_text_change",
          "mlp_text", "mlp_text_change"]
cl = P["cik"].values
rows = []
for m in MODELS:
    yh = preds[m].values
    r = {"model": m}
    for sp in ("train", "val", "test"):
        r[f"{sp}_mse"] = mse(yh[M[sp]], y[M[sp]])
        r[f"{sp}_r2"] = 1 - r[f"{sp}_mse"] / float(np.var(y[M[sp]]))
    r["test_rank_corr"] = float(np.mean([np.corrcoef(g[m], g["target_logvol"])[0, 1]
                                         for _, g in preds[te].groupby("date")]))
    r["test_bias"] = float((yh[te] - y[te]).mean())
    for ref in ("hist_vol", "mlp_fund"):
        if m != ref:
            e_m, e_r = (yh[te] - y[te]) ** 2, (preds[ref].values[te] - y[te]) ** 2
            r[f"d_vs_{ref}"], r[f"lo_vs_{ref}"], r[f"hi_vs_{ref}"] = cluster_bootstrap_ci(e_m, e_r, cl[te])
    if m in seed_scores:
        r["test_seed_sd"] = float(np.std(seed_scores[m]["test"]))
    rows.append(r)
met = pd.DataFrame(rows); met.to_csv("out/vol_metrics.csv", index=False)
yr = preds[te].assign(year=preds[te]["date"].dt.year)
pd.DataFrame([{"year": yv, **{m: mse(g[m], g["target_logvol"]) for m in MODELS}}
              for yv, g in yr.groupby("year")]).to_csv("out/vol_by_year.csv", index=False)
preds.to_parquet("out/vol_predictions.parquet", index=False)
json.dump(selected, open("out/selected.json", "w"), indent=1, default=str)
pd.set_option("display.width", 220)
print(met[["model", "train_mse", "val_mse", "test_mse", "test_r2", "test_rank_corr",
           "d_vs_hist_vol", "lo_vs_hist_vol", "hi_vs_hist_vol", "d_vs_mlp_fund",
           "lo_vs_mlp_fund", "hi_vs_mlp_fund"]].round(4).to_string(index=False))
log("done")
