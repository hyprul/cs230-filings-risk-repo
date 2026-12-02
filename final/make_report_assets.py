"""Write every number, table and figure the final report uses into REPORT_DIR (default ../report).

    data_summary.tex      \\newcommand macros (dataset sizes, coverage) used in the text
    table_vol.tex         forecasting results (validation + test)
    table_port.tex        test-period portfolios
    table_sweep.tex       hyperparameter sweep, best 3 configs per family (validation)
    table_ablation.tex    Risk Factors vs MD&A vs both
    table_beta.tex        Sharpe-loss network: beta sweep (validation)
    fig_main.pdf          left: learning curve of the full model; right: test growth of $1
    fig_by_year.pdf       test MSE per year for the main models

Usage:  python make_report_assets.py DATA_DIR [REPORT_DIR]
"""
import json, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates

data_dir = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "../report"
os.makedirs(OUT, exist_ok=True)
w = lambda name, s: open(f"{OUT}/{name}", "w").write(s)
f = lambda x, nd=3: "--" if pd.isna(x) else f"{x:.{nd}f}"

# One color per entity, fixed everywhere (validated categorical palette, slots 1-5 + gray).
C = {"mlp_text_change": "#257de0", "mlp_text": "#6a4ce2", "hist_vol": "#f47230", "mlp_fund": "#00b894",
     "equal_weight": "#f2a600", "sharpe_net": "#ee7fac", "spy": "#8a8a8a"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#9c9c9c", "lines.linewidth": 1.5})

# ---- dataset macros ---------------------------------------------------------------------------
P = pd.read_parquet("out/panel.parquet")
fil = pd.read_parquet(f"{data_dir}/filings.parquet")
s = P.groupby("split").agg(rows=("ticker", "size"), q=("date", "nunique"))
fund_cov = P[["log_assets", "liab_to_assets", "roa", "revenue_growth"]].notna().all(axis=1).mean()
num = lambda n: f"{int(n):,}".replace(",", "{,}")
mac = {"nFilings": num(len(fil)), "nFirmsFil": num(fil["cik"].nunique()), "nFirms": num(P["cik"].nunique()),
       "nRows": num(len(P)), "nTrain": num(s.loc["train", "rows"]), "nVal": num(s.loc["val", "rows"]),
       "nTest": num(s.loc["test", "rows"]), "qTrain": s.loc["train", "q"], "qVal": s.loc["val", "q"],
       "qTest": s.loc["test", "q"], "pctPrev": f"{100 * P['has_prev'].mean():.0f}",
       "pctFund": f"{100 * fund_cov:.0f}",
       "medWordsRF": num(fil["item_1A_words"].median()), "medWordsMDA": num(fil["item_7_words"].median()),
       "firstFiling": str(fil["filing_date"].min())[:4], "lastFiling": str(fil["filing_date"].max())[:4]}
w("data_summary.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))

# ---- forecasting table ------------------------------------------------------------------------
met = pd.read_csv("out/vol_metrics.csv").set_index("model")
L = {"hist_vol": "Trailing volatility", "ols_hist": "Linear, trailing vol.",
     "ridge_fund": "Ridge, fundamentals", "mlp_fund": "MLP, fundamentals",
     "ridge_text": "Ridge, + text", "ridge_text_change": "Ridge, + text + change",
     "mlp_text": "MLP, + text", "mlp_text_change": "MLP, + text + change (proposed)"}
best = met["val_mse"].idxmin()
ln = [r"\begin{tabular}{lccccc}", r"\toprule",
      r"Model & Val MSE & Test MSE & Test $R^2$ & Corr. & $\Delta$ vs.\ MLP fund.\ [95\% CI] \\", r"\midrule"]
for m, lab in L.items():
    r = met.loc[m]
    v = f(r.val_mse, 4); v = rf"\textbf{{{v}}}" if m == best else v
    t = f(r.test_mse, 4) + (rf"$\pm${r.test_seed_sd:.4f}" if not pd.isna(r.get("test_seed_sd", np.nan)) else "")
    ci = "--" if m == "mlp_fund" else rf"{r.d_vs_mlp_fund:+.4f} [{r.lo_vs_mlp_fund:+.4f}, {r.hi_vs_mlp_fund:+.4f}]"
    ln.append(rf"{lab} & {v} & {t} & {f(r.test_r2)} & {f(r.test_rank_corr)} & {ci} \\")
    if m in ("ols_hist", "mlp_fund"):
        ln.append(r"\midrule")
w("table_vol.tex", "\n".join(ln + [r"\bottomrule", r"\end{tabular}"]) + "\n")

# ---- portfolio table (test) -------------------------------------------------------------------
pm = pd.read_csv("out/portfolio_metrics.csv")
pm = pm[pm["split"] == "test"].set_index("portfolio")
PL = {"spy": "S\\&P 500 ETF (SPY), reference", "equal_weight": "Equal weight",
      "invvol_hist_vol": "Inv.-vol, trailing volatility", "invvol_mlp_fund": "Inv.-vol, MLP fundamentals",
      "invvol_mlp_text": "Inv.-vol, MLP + text", "invvol_mlp_text_change": "Inv.-vol, MLP + text + change (proposed)",
      "sharpe_net": "Sharpe-loss network (stretch)"}
ln = [r"\begin{tabular}{lcccccc}", r"\toprule",
      r"Portfolio & Ann.\ ret. & Ann.\ vol. & Sharpe & Max DD & Turnover & $p$ vs.\ trailing \\", r"\midrule"]
for k, lab in PL.items():
    if k not in pm.index:
        continue
    r = pm.loc[k]
    ln.append(rf"{lab} & {100 * r.ann_return:.1f}\% & {100 * r.ann_vol:.1f}\% & {r.sharpe:.2f} & "
              rf"{100 * r.max_drawdown:.1f}\% & {f(r.turnover, 2)} & {f(r.get('p_vs_invvol_hist_vol'), 2)} \\")
w("table_port.tex", "\n".join(ln + [r"\bottomrule", r"\end{tabular}"]) + "\n")

# ---- hyperparameter sweep, ablation, beta -----------------------------------------------------
sw = pd.read_csv("out/sweep.csv")
FN = {"mlp_fund": "Fundamentals", "mlp_text": "+ text", "mlp_text_change": "+ text + change"}
ln = [r"\begin{tabular}{llcccccc}", r"\toprule",
      r"Inputs & Hidden & PCA $k$ & Dropout & Weight decay & Epoch & Train MSE & Val MSE \\", r"\midrule"]
for fam, lab in FN.items():
    for _, r in sw[sw.family == fam].sort_values("val_mse").head(3).iterrows():
        k = "--" if r.pca_k == 0 else int(r.pca_k)
        ln.append(rf"{lab} & {r.hidden} & {k} & {r.dropout} & {r.wd:g} & {int(r.best_epoch)} & "
                  rf"{f(r.train_mse, 4)} & {f(r.val_mse, 4)} \\")
    ln.append(r"\midrule")
ln[-1] = r"\bottomrule"
w("table_sweep.tex", "\n".join(ln + [r"\end{tabular}"]) + "\n")
mac2 = {"nSweep": len(sw)}

ab = pd.read_csv("out/ablation.csv").set_index("sections")
AL = {"1A": "Risk Factors (Item 1A) only", "7": "MD\\&A (Item 7) only", "both": "Both sections"}
ln = [r"\begin{tabular}{lcc}", r"\toprule", r"Text input & Val MSE & Test MSE \\", r"\midrule"]
ln += [rf"{AL[k]} & {f(ab.loc[k, 'val_mse'], 4)} & {f(ab.loc[k, 'test_mse'], 4)} \\" for k in AL]
w("table_ablation.tex", "\n".join(ln + [r"\bottomrule", r"\end{tabular}"]) + "\n")

if os.path.exists("out/sharpe_sweep.csv"):
    bs = pd.read_csv("out/sharpe_sweep.csv")
    ln = [r"\begin{tabular}{lc}", r"\toprule", r"$\beta$ & Mean val.-quarter Sharpe (3 seeds) \\", r"\midrule"]
    ln += [rf"{r.beta:g} & {r.val_sharpe_mean:.2f} $\pm$ {r.val_sharpe_sd:.2f} \\" for _, r in bs.iterrows()]
    w("table_beta.tex", "\n".join(ln + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    mac2["bestBeta"] = f"{json.load(open('out/sharpe_selected.json'))['best_beta']:g}"
open(f"{OUT}/data_summary.tex", "a").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac2.items()))

# ---- figures ----------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
cv = pd.read_csv("out/curve_best.csv")
ax[0].plot(cv.epoch, cv.train_mse, color=C["mlp_text_change"], ls="--", label="train")
ax[0].plot(cv.epoch, cv.val_mse, color=C["mlp_text_change"], label="validation")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("MSE (log volatility)")
ax[0].set_title("MLP + text + change, seed 0", fontsize=9, loc="left")
ax[0].legend(frameon=False)
d = pd.read_parquet("out/portfolio_daily.parquet")
d = d[d["split"] == "test"]
for k, lab in [("spy", "SPY"), ("equal_weight", "Equal weight"), ("invvol_hist_vol", "Inv.-vol, trailing"),
               ("invvol_mlp_fund", "Inv.-vol, fundamentals"), ("invvol_mlp_text_change", "Inv.-vol, text + change")]:
    col = C.get(k.replace("invvol_", ""), C.get(k))
    ax[1].plot((1 + d[k].fillna(0)).cumprod(), color=col, lw=1.5 if "change" in k else 1.1, label=lab)
ax[1].set_ylabel("growth of $1"); ax[1].set_title("Test period", fontsize=9, loc="left")
ax[1].legend(frameon=False, fontsize=7.5)
ax[1].xaxis.set_major_locator(mdates.YearLocator()); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_main.pdf"); plt.close(fig)

by = pd.read_csv("out/vol_by_year.csv")
fig, ax = plt.subplots(figsize=(3.8, 2.5))
x = np.arange(len(by)); wdt = 0.2
for j, (m, lab) in enumerate([("hist_vol", "Trailing vol."), ("mlp_fund", "MLP, fundamentals"),
                              ("mlp_text", "MLP, + text"), ("mlp_text_change", "MLP, + text + change")]):
    ax.bar(x + (j - 1.5) * wdt, by[m], width=wdt - 0.03, color=C[m], label=lab)
ax.set_xticks(x); ax.set_xticklabels(by["year"].astype(int)); ax.set_ylabel("test MSE")
ax.grid(axis="x", visible=False); ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_by_year.pdf"); plt.close(fig)
print("wrote report assets to", OUT)
