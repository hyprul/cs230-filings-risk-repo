"""Writes the milestone's generated files into ../milestone/: data_summary.tex (dataset counts),
results_vol.tex, results_port.tex (tables) and fig_results.pdf (learning curves + cumulative returns)."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates

OUT = "../report"
met = pd.read_csv("out/vol_metrics.csv").set_index("model")
dg = pd.read_csv("out/vol_diagnostics.csv").set_index("model")
seeds = json.load(open("out/mlp_seeds.json"))

# --- forecasting table
L = {"hist_vol": "Trailing volatility", "ols_hist": "Linear on trailing vol.", "ridge_sector": "Ridge + sector",
     "ridge_text": "Ridge + sector + text", "mlp_text_pca": "MLP + text, PCA-32 (ours)", "mlp_text_full": "MLP + text, all dims"}
best = met.val_mse.idxmin()
ln = [r"\begin{tabular}{lccccc}", r"\toprule",
      r"Model & Train MSE & Val MSE & Val $R^2$ & $\Delta$MSE [95\% CI] & Rank corr. \\", r"\midrule"]
for m, lab in L.items():
    r, d = met.loc[m], dg.loc[m]
    v = f"{r.val_mse:.4f}"; v = rf"\textbf{{{v}}}" if m == best else v
    if m.startswith("mlp"):
        v += rf"$\pm${np.std(seeds[m + '_seed_val_mse']):.4f}"
    ci = "--" if m == "hist_vol" else rf"{d.d_vs_hist:+.4f} [{d.lo:+.4f}, {d.hi:+.4f}]"
    ln.append(rf"{lab} & {r.train_mse:.4f} & {v} & {r.val_r2:.3f} & {ci} & {d.within_q_corr:.3f} \\")
ln += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/results_vol.tex", "w").write("\n".join(ln) + "\n")

# --- portfolio table
pm = pd.read_csv("out/portfolio_metrics.csv").set_index("portfolio")
PL = {"spy": "S\\&P 500 ETF (SPY), reference", "equal_weight": "Equal weight", "invvol_hist_vol": "Inv.-vol, trailing volatility",
      "invvol_ridge_sector": "Inv.-vol, ridge + sector", "invvol_ridge_text": "Inv.-vol, ridge + text",
      "invvol_mlp_text_pca": "Inv.-vol, MLP + text (PCA-32), ours", "invvol_mlp_text_full": "Inv.-vol, MLP + text (all dims)"}
f = lambda x, nd=2: "--" if pd.isna(x) else f"{x:.{nd}f}"
ln = [r"\begin{tabular}{lcccccc}", r"\toprule",
      r"Portfolio & Ann.\ ret. & Ann.\ vol. & Sharpe & Max DD & Turnover & $p$ vs.\ trailing \\", r"\midrule"]
for k, lab in PL.items():
    r = pm.loc[k]
    ln.append(rf"{lab} & {100 * r.ann_return:.1f}\% & {100 * r.ann_vol:.1f}\% & {r.sharpe:.2f} & "
              rf"{100 * r.max_drawdown:.1f}\% & {f(r.turnover)} & {f(r.get('p_vs_hist'))} \\")
ln += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/results_port.tex", "w").write("\n".join(ln) + "\n")

# --- dataset counts used in the text
P = pd.read_parquet("out/panel.parquet")
fl = pd.read_parquet("filings.parquet", columns=["item_1A_words", "item_7_words"])
s = P.groupby("split").agg(rows=("ticker", "size"), q=("date", "nunique"))
words = lambda c: f"{int(fl[c].median()):,}".replace(",", "{,}")
mac = dict(nFilingsRaw=len(fl), nFilings=int(((fl.item_1A_words >= 200) & (fl.item_7_words >= 200)).sum()),
           nFirms=P.cik.nunique(), nRows=len(P), nTrain=s.loc["train", "rows"], nVal=s.loc["val", "rows"],
           qTrain=s.loc["train", "q"], qVal=s.loc["val", "q"],
           pctPrevVal=f"{100 * P[P.split == 'val'].has_prev.mean():.0f}",
           medWordsRF=words("item_1A_words"), medWordsMDA=words("item_7_words"))
open(f"{OUT}/data_summary.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))

# --- figure
plt.rcParams.update({"font.size": 9.5})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
for k, c, lab in [("mlp_text_full", "C3", "all dims"), ("mlp_text_pca", "C0", "PCA-32")]:
    cv = pd.read_csv(f"out/curve_{k}.csv")
    ax[0].plot(cv.epoch, cv.train_mse, c=c, ls="--", lw=1, label=f"{lab}: train")
    ax[0].plot(cv.epoch, cv.monitor_mse, c=c, lw=1.2, label=f"{lab}: held-out")
ax[0].set_ylim(0, 0.15); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("MSE (log vol.)"); ax[0].legend(frameon=False, fontsize=8)
d = pd.read_parquet("out/portfolio_daily.parquet")
for k, lab, c in [("spy", "SPY", "0.5"), ("equal_weight", "Equal weight", "C2"),
                  ("invvol_hist_vol", "Inv.-vol, trailing", "C1"), ("invvol_mlp_text_pca", "Inv.-vol, MLP+text", "C0")]:
    ax[1].plot((1 + d[k].fillna(0)).cumprod(), label=lab, c=c, lw=1.1)
ax[1].set_ylabel("growth of $1"); ax[1].set_ylim(0.9, None)
ax[1].legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
ax[1].xaxis.set_major_locator(mdates.MonthLocator()); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_results.pdf")
print("wrote", OUT + "/{data_summary.tex, results_vol.tex, results_port.tex, fig_results.pdf}")
