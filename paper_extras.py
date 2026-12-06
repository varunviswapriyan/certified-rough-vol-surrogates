#!/usr/bin/env python3
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import certified_rv as c

ML = ["Heston", "Bates", "rough Bergomi"]
OK = c.OKABE
plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 6.8})


def letter(ax, k):
    ax.text(-0.02, 1.04, "(%s)" % "abcdefgh"[k], transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="right")


def pmv(s):
    return float(str(s).split("±")[0])


def pms(s):
    return float(str(s).split("±")[1])


def save(fig, figdir, name):
    fig.savefig(os.path.join(figdir, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def find_surface(tag, market_dirs):
    for d in market_dirs:
        f = os.path.join(d, tag + ".csv")
        if os.path.exists(f):
            return f
    return None


def arbitrage_inside_mask(data, surs):
    rows = []
    for model in c.MODELS:
        G = data[model]["G"]
        inG = np.array([np.all(G.ravel()[np.nonzero(r)[0]]) for r in c.A_CON])
        for split, name in [("pool", "prior test"), ("shift_hard", "shifted (hard)")]:
            sp = data[model][split]
            ok = c.valid_rows(sp, G)
            x = c.to_x(sp["theta"][ok], model)
            row = [c.MODEL_LABEL[model], name, int(inG.sum())]
            for arch in ["iv", "ivpen", "cons"]:
                vals = []
                for s in surs[model][arch]:
                    cc = s.prices(x)
                    v = cc.reshape(len(cc), -1) @ c.A_CON.T + c.B_CON
                    vals.append(100 * (v < -1e-8)[:, inG].any(1).mean())
                row.append("%.1f ± %.1f" % (np.mean(vals), np.std(vals)))
            rows.append(row)
    return pd.DataFrame(rows, columns=["Model", "Test set", "conditions in G", "IV-MLP", "IV-MLP+pen", "CSC (ours)"])


def common_mask(data, cfg, out, market_dirs):
    Gc = data["heston"]["G"] & data["bates"]["G"] & data["rbergomi"]["G"]
    rows = []
    for f in sorted(glob.glob(os.path.join(out, "e8_cache", "*_fast.json"))):
        tag = os.path.basename(f).replace("_fast.json", "")
        csv = find_surface(tag, market_dirs)
        if csv is None:
            continue
        y, sd = c._e8_load_surface(csv)
        fits = json.load(open(f))
        G = Gc & np.isfinite(y) & np.isfinite(sd)
        r = dict(date=tag.replace("spx_", ""), n=int(G.sum()))
        for m in c.MODELS:
            iv = c.exact_iv(m, np.array(fits[m]["theta"])[None], cfg, seed=555)[0]
            Gm = G & np.isfinite(iv)
            r[m] = float(1e4 * np.sqrt(np.mean((iv - y)[Gm] ** 2)))
        rows.append(r)
    daily = pd.DataFrame(rows)
    summary = []
    d22 = daily[daily.date.str.startswith("2022")]
    for label, x in [("all days of 2022", d22), ("excluding 2022-11-25", d22[d22.date != "2022-11-25"])]:
        best = x[["heston", "bates", "rbergomi"]].idxmin(axis=1).value_counts() / len(x)
        for m in c.MODELS:
            summary.append([label, c.MODEL_LABEL[m], round(x[m].median(), 1), round(x[m].quantile(0.25), 1),
                            round(x[m].quantile(0.75), 1), round(100 * best.get(m, 0)), ""])
        for o in ["heston", "bates"]:
            dl = x["rbergomi"] - x[o]
            summary.append([label, "rough Bergomi vs " + c.MODEL_LABEL[o], round(dl.median(), 1), "", "",
                            round(100 * (dl < 0).mean()), "%.1e" % wilcoxon(dl).pvalue])
    cols = ["Sample", "Model / comparison", "median RMSE or difference (bp)", "Q1", "Q3", "% days best / better", "Wilcoxon p"]
    return daily, pd.DataFrame(summary, columns=cols), int(Gc.sum()), int(data["rbergomi"]["G"].sum())


def fig_surfaces(data, surs, figdir):
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.4))
    for j, model in enumerate(c.MODELS):
        D = data[model]
        G = D["G"]
        sp = D["pool"]
        ok = c.valid_rows(sp, G)
        x = c.to_x(sp["theta"][ok][:1], model)
        ref = sp["iv"][ok][0]
        iv = c.Ensemble(surs[model]["cons"]).prices_and_iv(x)[1][0]
        for jj, col in [(0, OK[0]), (3, OK[1]), (7, OK[2])]:
            m_ = G[jj]
            ax[0, j].plot(c.LOGK[m_], ref[jj][m_], "o", color=col, ms=3)
            ax[0, j].plot(c.LOGK[m_], iv[jj][m_], "-", color=col, label=f"T = {c.TGRID[jj]}")
        ax[0, j].set_title(c.MODEL_LABEL[model])
        ax[0, j].set_xlabel("log-moneyness k")
        ax[0, j].set_ylabel("implied volatility")
        ax[0, j].legend(frameon=False)
        letter(ax[0, j], j)
        xa = c.to_x(sp["theta"][ok], model)
        ea = np.abs(c.Ensemble(surs[model]["cons"]).prices_and_iv(xa)[1] - sp["iv"][ok])
        mm = np.where(G, np.nanmedian(ea, 0) * 1e4, np.nan)
        im = ax[1, j].imshow(mm, aspect="auto", cmap="viridis", origin="lower")
        ax[1, j].set_yticks(range(c.NT))
        ax[1, j].set_yticklabels(c.TGRID)
        ax[1, j].set_xticks(range(0, c.NK, 2))
        ax[1, j].set_xticklabels(np.round(c.LOGK[::2], 2))
        ax[1, j].set_xlabel("log-moneyness k")
        ax[1, j].set_ylabel("maturity T")
        ax[1, j].set_title(c.MODEL_LABEL[model])
        plt.colorbar(im, ax=ax[1, j], label="median |IV error| (bp)")
        letter(ax[1, j], j + 3)
    save(fig, figdir, "fig02_surfaces_errors")


def figs_from_tables(T, figdir):
    d = pd.read_csv(T + "T2_accuracy_arbitrage.csv")
    d = d[d["Test set"] == "prior test"]
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7))
    for k, arch in enumerate(["IV-MLP", "IV-MLP+pen", "CSC (ours)"]):
        for a, col in zip(ax, ["% surfaces w/ arb. (tol 1e-8)", "IV RMSE (bp)", "99% |err| (bp)"]):
            x = d[d.Surrogate == arch]
            a.bar(np.arange(3) + (k - 1) * 0.26, [pmv(v) for v in x[col]], 0.26,
                  yerr=[pms(v) for v in x[col]], color=OK[k], label=arch, capsize=2)
    for k, (a, yl) in enumerate(zip(ax, ["surfaces with static arbitrage (%)", "IV RMSE (bp)",
                                          "99th percentile of |IV error| (bp)"])):
        a.set_xticks(range(3))
        a.set_xticklabels(ML)
        a.set_ylabel(yl)
        letter(a, k)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, figdir, "fig03_arbitrage_accuracy")

    d = pd.read_csv(T + "T3_coverage_prior.csv")
    d["cov"] = d["Empirical coverage (mean ± sd)"].map(pmv)
    meths = ["CP-abs", "CP-norm (GBM)", "CP-norm (ens. spread)", "Ensemble ±z (pointwise)", "Ensemble ±z (Bonferroni)"]
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7), sharey=True)
    for j, m in enumerate(ML):
        for k, meth in enumerate(meths):
            x = d[(d.Model == m) & (d.Method == meth)].sort_values("alpha", ascending=False)
            ax[j].plot(1 - x.alpha, x["cov"], "o-", color=OK[k], label=meth, ms=3.5)
        ax[j].plot([0.75, 1], [0.75, 1], "k--", lw=0.8, label="nominal" if j == 0 else None)
        ax[j].set_title(m)
        ax[j].set_xlabel("nominal coverage 1-α")
        ax[j].set_xlim(0.78, 1.0)
        letter(ax[j], j)
    ax[0].set_ylabel("empirical simultaneous coverage")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, figdir, "fig04_coverage_prior")

    t = pd.read_csv(T + "T3b_coverage_shift.csv")
    t["cov"] = t["Empirical coverage"].map(pmv)
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7), sharey=True)
    for j, m in enumerate(ML):
        for k, meth in enumerate(["CP-abs", "CP-norm (GBM)", "Weighted CP-norm (ours)"]):
            vals = [t[(t.Model == m) & (t.Shift == sc) & (t.Method == meth) & (t.Nominal == 0.9)]["cov"].iloc[0]
                    for sc in ["concentrated", "hard"]]
            ax[j].bar(np.arange(2) + (k - 1) * 0.26, vals, 0.26, color=OK[k], label=meth)
        ax[j].axhline(0.9, color="k", ls="--", lw=0.8, label="nominal 0.90" if j == 0 else None)
        ax[j].set_xticks(range(2))
        ax[j].set_xticklabels(["concentrated shift", "hard shift"])
        ax[j].set_title(m)
        ax[j].set_ylim(0, 1)
        letter(ax[j], j)
    ax[0].set_ylabel("coverage at nominal 0.90")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, figdir, "fig05_coverage_shift")

    d = pd.read_csv(T + "T4_gate.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7))
    for j, m in enumerate(ML):
        for name, ls in [("prior", "-"), ("hard", "--")]:
            x = d[(d.Model == m) & (d["Test distribution"] == name)]
            ax[j].plot(x["kappa (spreads)"], x["% unsafe (ungated surrogate)"], ls, color=OK[3], marker="o", ms=3,
                       label=f"ungated surrogate, unsafe ({name})")
            ax[j].plot(x["kappa (spreads)"], x["% unsafe (gated)"], ls, color=OK[2], marker="s", ms=3,
                       label=f"gated surrogate, unsafe ({name})")
            ax[j].plot(x["kappa (spreads)"], x["% exact calls"], ls, color=OK[0], marker="^", ms=3,
                       label=f"reference calls ({name})")
        ax[j].axhline(10, color="k", lw=0.7, ls=":", label="α = 10%" if j == 0 else None)
        ax[j].set_xscale("log")
        ax[j].set_xlabel("tolerance κ (half-spreads)")
        ax[j].set_xticks([0.5, 1, 2, 4, 8])
        ax[j].set_xticklabels(["0.5", "1", "2", "4", "8"])
        ax[j].minorticks_off()
        ax[j].set_title(m)
        letter(ax[j], j)
    ax[0].set_ylabel("% of evaluations")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout()
    save(fig, figdir, "fig07_gate")

    d = pd.read_csv(T + "T5_point_calibration.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for k, meth in enumerate(["exact pricer", "surrogate only", "certified (κ=2)"]):
        x = d[d.Method == meth]
        ax[0].bar(np.arange(3) + (k - 1) * 0.26, x["median time (s)"], 0.26, color=OK[k],
                  label=meth.replace("exact pricer", "reference pricer"))
        ax[1].bar(np.arange(3) + (k - 1) * 0.26, x["median fit RMSE (spreads, exact pricer)"], 0.26, color=OK[k])
    for k, a in enumerate(ax):
        a.set_xticks(range(3))
        a.set_xticklabels(ML)
        letter(a, k)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("median wall-clock time (s)")
    ax[1].set_ylabel("fit RMSE (half-spreads, reference pricer)")
    ax[1].axhline(np.sqrt(0.25), color="k", ls=":", lw=0.8, label="quote noise level")
    h, l = ax[0].get_legend_handles_labels()
    h2, l2 = ax[1].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, figdir, "fig08_point_calibration")

    d = pd.read_csv(T + "T6_bayesian.csv")
    p = pd.read_csv(T + "T3_coverage_prior.csv")
    cw = {m: p[(p.Model == m) & (p.Method == "CP-norm (GBM)") & (p.alpha == 0.1)]["Median width (spreads)"].iloc[0]
          for m in ["Heston", "rough Bergomi"]}
    kinds = [("naive", "plug-in surrogate"), ("aware", "certificate-aware"), ("exact", "reference pricer"),
             ("DA", "delayed acceptance")]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
    for j, m in enumerate(["Heston", "rough Bergomi"]):
        for k, (kind, lab) in enumerate(kinds):
            x = d[(d.Model == m) & (d.posterior == kind)]
            if len(x):
                ax[j].plot(x["noise (x half-spread)"], x["coverage of 90% CI"], marker="o", color=OK[[3, 2, 7, 0][k]],
                           label=lab, ms=3.5, ls=["-", "-", ":", "--"][k])
        ax[j].axhline(0.9, color="k", lw=0.8, ls="--", label="nominal 0.90" if j == 0 else None)
        ax[j].set_xscale("log")
        ax[j].set_title(f"{m} (median certificate {cw[m]:.2f} hs)")
        ax[j].set_xlabel("quote noise (half-spreads)")
        letter(ax[j], j)
    ax[0].set_ylabel("coverage of 90% credible intervals")
    ax[0].set_ylim(0.4, 1.02)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, figdir, "fig09_posterior_coverage")


def fig_market(out, T, figdir, market_dirs, days):
    fig, AX = plt.subplots(2, 4, figsize=(7.6, 4.6))
    k = 0
    for r, tag in enumerate(days):
        full = os.path.join(out, "e8_cache", f"{tag}_full.json")
        csv = find_surface(tag, market_dirs)
        if not os.path.exists(full) or csv is None:
            continue
        post = json.load(open(full))
        y, sd = c._e8_load_surface(csv)
        js = [j for j in range(c.NT) if np.isfinite(y[j]).sum() >= 4][:3]
        ax = AX[r]
        for a_i, j in enumerate(js):
            ax[a_i].errorbar(c.LOGK, y[j], yerr=sd[j], fmt="o", color="k", ms=2.5, lw=0.8,
                             label="SPX quotes, error bar = half-spread")
            for k_, model in enumerate(post):
                q5, q50, q95 = np.nanquantile(np.array(post[model]["ivs"])[:, j], [0.05, 0.5, 0.95], 0)
                ax[a_i].plot(c.LOGK, q50, color=OK[k_ + 2], lw=1.2, label=c.MODEL_LABEL[model])
                ax[a_i].fill_between(c.LOGK, q5, q95, color=OK[k_ + 2], alpha=0.25)
            ax[a_i].set_title(f"T = {c.TGRID[j]}")
            ax[a_i].set_xlabel("log-moneyness k", fontsize=7.5)
            letter(ax[a_i], k)
            k += 1
        ax[0].set_ylabel("implied volatility")
        ax[-1].hist(post["rbergomi"]["H"], bins=30, color=OK[4], density=True)
        ax[-1].set_xlabel("H", fontsize=7.5)
        ax[-1].set_ylabel("posterior density")
        letter(ax[-1], k)
        k += 1
    h, l = AX[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, figdir, "fig14_market_two_days")

    R = json.load(open(os.path.join(out, "results.json")))
    E = R["E8"]
    D = pd.read_csv(T + "T10b_market_daily.csv")
    D["dt"] = pd.to_datetime(D.date.str.replace("spx_", ""))
    Dy = D[D.dt.dt.year == 2022]
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True)
    for k_, m in enumerate(ML):
        d_ = Dy[Dy.model == m].sort_values("dt")
        ax[0].plot(d_.dt, d_.rmse_bp, "-", lw=1, color=OK[k_ + 2], label=m)
    ax[0].set_ylabel("fit RMSE (bp of implied volatility)")
    ax[0].legend(frameon=False, ncol=3, loc="upper left")
    letter(ax[0], 0)
    d_ = Dy[Dy.model == "rough Bergomi"].sort_values("dt")
    ax[1].plot(d_.dt, d_.H, ".", color=OK[4], ms=4, label="point calibration, every day")
    for key, v in E.items():
        if key.endswith("|H") and "2022" in key:
            t_ = pd.Timestamp(key.split("|")[0].replace("spx_", ""))
            ax[1].errorbar([t_], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="s", color="k", ms=3, capsize=2)
    ax[1].plot([], [], "s", color="k", ms=3, label="posterior mean and 90% interval, every tenth day")
    ax[1].axhline(0.5, color="gray", ls=":", lw=0.8, label="H = 0.5")
    ax[1].set_ylabel("Hurst exponent H")
    ax[1].legend(frameon=False, loc="upper left")
    ax[1].set_ylim(0, 0.55)
    letter(ax[1], 1)
    fig.autofmt_xdate()
    fig.tight_layout()
    save(fig, figdir, "fig15_market_timeseries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--market-dir", action="append", default=[])
    ap.add_argument("--preset", default="paper")
    ap.add_argument("--days", default="spx_2022-09-13,spx_2026-12-04")
    ap.add_argument("--skip-common-mask", action="store_true")
    a = ap.parse_args()

    out = a.out
    T = os.path.join(out, "tables") + os.sep
    figdir = os.path.join(out, "paper_figures")
    os.makedirs(figdir, exist_ok=True)
    cfg = c.PRESETS[a.preset]
    c.OUT = out
    c.LOG = c.Logger(os.path.join(out, "paper_extras_log.txt"))

    data = {m: c.load_or_make_data(m, cfg, out, 1, False) for m in c.MODELS}
    surs = {m: c.get_surrogates(m, data[m], cfg, False, 1)[0] for m in c.MODELS}

    t5 = arbitrage_inside_mask(data, surs)
    t5.to_csv(T + "T2b_arbitrage_inside_mask.csv", index=False)
    print(t5.to_string(index=False))

    if a.market_dir and not a.skip_common_mask:
        daily, summary, n_common, n_rb = common_mask(data, cfg, out, a.market_dir)
        print(f"common mask {n_common} points, rough Bergomi mask {n_rb} points")
        daily.to_csv(T + "T12b_common_mask_daily.csv", index=False)
        summary.to_csv(T + "T12c_common_mask_summary.csv", index=False)
        print(summary.to_string(index=False))

    fig_surfaces(data, surs, figdir)
    figs_from_tables(T, figdir)
    if a.market_dir:
        fig_market(out, T, figdir, a.market_dir, a.days.split(","))
    print("figures written to", figdir)


if __name__ == "__main__":
    main()
