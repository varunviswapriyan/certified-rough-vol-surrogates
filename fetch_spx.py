#!/usr/bin/env python3
import argparse, datetime as dt
import numpy as np, pandas as pd
from scipy.special import ndtr

LOGK = np.round(np.linspace(-0.4, 0.3, 9), 6)
TGRID = np.array([0.04, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0])


def black_call(F, K, T, s):
    sw = np.maximum(s * np.sqrt(T), 1e-12); d1 = (np.log(F / K) + 0.5 * sw * sw) / sw
    return F * ndtr(d1) - K * ndtr(d1 - sw)


def black_vega(F, K, T, s):
    sw = np.maximum(s * np.sqrt(T), 1e-12); d1 = (np.log(F / K) + 0.5 * sw * sw) / sw
    return F * np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) * np.sqrt(T)


def implied_vol_call(c, F, K, T):
    lo = np.full(np.shape(c), 1e-4); hi = np.full(np.shape(c), 5.0)
    ok = (c > np.maximum(F - K, 0) + 1e-10) & (c < F)
    for _ in range(100):
        mid = 0.5 * (lo + hi); p = black_call(F, K, T, mid)
        lo = np.where(p < c, mid, lo); hi = np.where(p >= c, mid, hi)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def slice_iv(df, T):
    df = df[(df.bid > 0) & (df.ask > df.bid)].copy()
    df["mid"] = 0.5 * (df.bid + df.ask)
    piv = df.pivot_table(index="K", columns="cp", values=["mid", "bid", "ask"], aggfunc="mean").dropna()
    if len(piv) < 5:
        return None
    K = piv.index.values; cpd = piv["mid"]["C"].values - piv["mid"]["P"].values
    atm = np.argsort(np.abs(cpd))[:min(12, len(K))]
    A = np.vstack([np.ones(len(atm)), -K[atm]]).T
    (a, D), *_ = np.linalg.lstsq(A, cpd[atm], rcond=None)
    if not (0.5 < D < 1.1):
        return None
    F = a / D
    rows = []
    for cp in ["C", "P"]:
        sub = df[df.cp == cp]
        sub = sub[(sub.K > F) if cp == "C" else (sub.K <= F)]
        if sub.empty:
            continue
        c_und = sub.mid.values / D
        if cp == "P":
            c_und = c_und + (F - sub.K.values)
        iv = implied_vol_call(c_und, F, sub.K.values, T)
        hs = (sub.ask.values - sub.bid.values) / 2 / D / np.maximum(black_vega(F, sub.K.values, T, np.nan_to_num(iv, nan=0.2)), 1e-12)
        rel = (sub.ask.values - sub.bid.values) / sub.mid.values
        for Kk, v, h, r in zip(sub.K.values, iv, hs, rel):
            if np.isfinite(v) and r < 1.0:
                rows.append((np.log(Kk / F), v, h))
    if len(rows) < 5:
        return None
    t = pd.DataFrame(rows, columns=["k", "iv", "hs"]).sort_values("k")
    t = t.groupby("k", as_index=False).mean()
    return F, D, t


def to_grid(slices):
    per = []
    for T, t in sorted(slices, key=lambda z: z[0]):
        inside = (LOGK >= t.k.min()) & (LOGK <= t.k.max())
        iv = np.where(inside, np.interp(LOGK, t.k, t.iv), np.nan)
        hs = np.where(inside, np.interp(LOGK, t.k, t.hs), np.nan)
        per.append((T, iv, hs))
    Ts = np.array([p[0] for p in per]); W = np.array([p[1] ** 2 * p[0] for p in per]); HS = np.array([p[2] for p in per])
    out = []
    for Tg in TGRID:
        j = np.searchsorted(Ts, Tg)
        if j == 0 or j == len(Ts):
            if j < len(Ts) and abs(Ts[j] - Tg) < 1e-3: j = j + 1
            else: continue
        T0, T1 = Ts[j - 1], Ts[j]; wgt = (Tg - T0) / (T1 - T0)
        for i, k in enumerate(LOGK):
            w = (1 - wgt) * W[j - 1, i] + wgt * W[j, i]; h = (1 - wgt) * HS[j - 1, i] + wgt * HS[j, i]
            if np.isfinite(w) and w > 0 and np.isfinite(h):
                out.append((Tg, k, np.sqrt(w / Tg), h))
    return pd.DataFrame(out, columns=["T", "k", "iv", "half_spread"])


def from_yahoo():
    import yfinance as yf
    tk = yf.Ticker("^SPX"); today = dt.date.today(); slices = []
    for e in tk.options:
        T = ((dt.date.fromisoformat(e) - today).days + 0.5) / 365.0
        if T < 0.02 or T > 2.3:
            continue
        ch = tk.option_chain(e)
        df = pd.concat([ch.calls.assign(cp="C"), ch.puts.assign(cp="P")])
        df = df.rename(columns={"strike": "K"})[["K", "cp", "bid", "ask"]]
        r = slice_iv(df, T)
        if r: slices.append((T, r[2]))
    return today.isoformat(), slices


def from_optionmetrics(path, date=None):
    om = pd.read_csv(path)
    om["date"] = pd.to_datetime(om["date"]); om["exdate"] = pd.to_datetime(om["exdate"])
    d = pd.to_datetime(date) if date else om["date"].max()
    om = om[om.date == d]
    if "symbol" in om:
        pass
    slices = []
    for e, g in om.groupby("exdate"):
        T = (e - d).days / 365.0
        if T < 0.02 or T > 2.3:
            continue
        df = pd.DataFrame(dict(K=g.strike_price.values / 1000.0, cp=g.cp_flag.values, bid=g.best_bid.values, ask=g.best_offer.values))
        r = slice_iv(df, T)
        if r: slices.append((T, r[2]))
    return d.date().isoformat(), slices


def _hd_files(path):
    import glob, os, zipfile
    paths = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "*"), recursive=True))
    for p in paths:
        low = p.lower()
        if low.endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                for n in sorted(z.namelist()):
                    if n.lower().endswith((".csv", ".csv.gz")) and not n.startswith("__MACOSX"):
                        yield n, z.open(n)
        elif low.endswith((".csv", ".csv.gz")):
            yield p, p


def from_historicaldata(path, skip_existing=True, outdir="."):
    import os
    need = ["underlying", "expiration", "type", "strike", "quote_date", "bid", "ask"]
    done = 0
    for name, f in _hd_files(path):
        try:
            df = pd.read_csv(f, usecols=lambda c: c.strip().lower() in need,
                             compression="gzip" if str(name).lower().endswith(".gz") else None, low_memory=False)
        except ValueError as e:
            print(f"skip {name}: {e}"); continue
        df.columns = [c.strip().lower() for c in df.columns]
        if not set(need) <= set(df.columns):
            print(f"skip {name}: missing columns {sorted(set(need) - set(df.columns))}"); continue
        df["underlying"] = df.underlying.astype(str).str.strip().str.upper()
        df = df[df.underlying.isin(["SPX", "SPXW"])]
        if df.empty:
            continue
        df["quote_date"] = pd.to_datetime(df.quote_date); df["expiration"] = pd.to_datetime(df.expiration)
        df["cp"] = df["type"].astype(str).str.strip().str[0].str.upper()
        df = df[df.cp.isin(["C", "P"])]
        for d, gd in df.groupby("quote_date"):
            out = os.path.join(outdir, f"spx_{d.date().isoformat()}.csv")
            if skip_existing and os.path.exists(out):
                continue
            slices = []
            for e, g in gd.groupby("expiration"):
                if g.underlying.nunique() > 1:
                    g = g[g.underlying == "SPXW"]
                T = ((e - d).days + (0.0 if (g.underlying == "SPX").all() else 0.27)) / 365.0
                if T < 0.02 or T > 2.3:
                    continue
                r = slice_iv(pd.DataFrame(dict(K=g.strike.values.astype(float), cp=g.cp.values,
                                               bid=g.bid.values.astype(float), ask=g.ask.values.astype(float))), T)
                if r: slices.append((T, r[2]))
            if len(slices) < 2:
                print(f"{d.date()}: too few usable expiries, skipped"); continue
            gr = to_grid(slices); gr.to_csv(out, index=False); done += 1
            print(f"{d.date()}: {len(slices)} expiries -> {len(gr)} grid quotes -> {out}")
    print(f"done: {done} new daily surfaces")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["yahoo", "optionmetrics", "historicaldata"], default="yahoo")
    ap.add_argument("--file", help="OptionMetrics CSV export")
    ap.add_argument("--date", help="trade date (YYYY-MM-DD) to extract from the OptionMetrics file; default = latest")
    ap.add_argument("--dir", help="historicaldata: folder (or .zip / .csv) holding the daily files")
    ap.add_argument("--outdir", default=".", help="historicaldata: where to write spx_<date>.csv files")
    ap.add_argument("--force", action="store_true", help="historicaldata: rebuild dates that already exist")
    a = ap.parse_args()
    if a.source == "historicaldata":
        from_historicaldata(a.dir, skip_existing=not a.force, outdir=a.outdir); raise SystemExit
    date, slices = from_yahoo() if a.source == "yahoo" else from_optionmetrics(a.file, a.date)
    g = to_grid(slices)
    out = f"spx_{date}.csv"; g.to_csv(out, index=False)
    print(f"{len(slices)} expiries parsed -> {len(g)} grid quotes written to {out}")
    print(g.pivot(index="T", columns="k", values="iv").round(3).to_string())
