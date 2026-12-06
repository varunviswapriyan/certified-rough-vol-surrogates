#!/usr/bin/env python3
import os, sys, json, time, math, argparse, hashlib, warnings, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr, ndtri, expit
from scipy.optimize import least_squares
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*balance properties of Sobol.*")

PRESETS = {
    "smoke": dict(
        n_train={"heston": 1200, "bates": 1200, "rbergomi": 400},
        n_val={"heston": 200, "bates": 200, "rbergomi": 100},
        n_err={"heston": 300, "bates": 300, "rbergomi": 150},
        n_pool={"heston": 600, "bates": 600, "rbergomi": 300},
        n_shift={"heston": 200, "bates": 200, "rbergomi": 100},
        rb_paths_train=500, rb_paths_hf=1000, rb_spy=100,
        hidden=[32, 32], epochs=8, batch=128, lr=3e-3, seeds=2,
        n_cal=250, cp_repeats=20,
        n_point_targets=2, mcmc_D=4, mcmc_burn=300, mcmc_keep=300, mcmc_thin=10,
        noise_levels=[0.1, 1.0], misspec_paths=4000, exotic_post=6,
        exotic_paths=1000, showcase_chains=2,
    ),
    "quick": dict(
        n_train={"heston": 4000, "bates": 5000, "rbergomi": 2500},
        n_val={"heston": 500, "bates": 500, "rbergomi": 250},
        n_err={"heston": 800, "bates": 800, "rbergomi": 400},
        n_pool={"heston": 2500, "bates": 2500, "rbergomi": 900},
        n_shift={"heston": 600, "bates": 600, "rbergomi": 300},
        rb_paths_train=1000, rb_paths_hf=4000, rb_spy=200,
        hidden=[64, 64, 64], epochs=60, batch=256, lr=2e-3, seeds=3,
        n_cal=1000, cp_repeats=100,
        n_point_targets=8, mcmc_D=24, mcmc_burn=2500, mcmc_keep=2500, mcmc_thin=25,
        noise_levels=[0.1, 0.3, 1.0], misspec_paths=40000, exotic_post=24,
        exotic_paths=6000, showcase_chains=4,
    ),
    "medium": dict(
        n_train={"heston": 15000, "bates": 20000, "rbergomi": 9000},
        n_val={"heston": 1000, "bates": 1000, "rbergomi": 500},
        n_err={"heston": 2000, "bates": 2000, "rbergomi": 1000},
        n_pool={"heston": 6000, "bates": 6000, "rbergomi": 2500},
        n_shift={"heston": 1500, "bates": 1500, "rbergomi": 600},
        rb_paths_train=2000, rb_paths_hf=8000, rb_spy=250,
        hidden=[128, 128, 128, 128], epochs=200, batch=256, lr=2e-3, seeds=5,
        n_cal=2500, cp_repeats=200,
        n_point_targets=15, mcmc_D=60, mcmc_burn=3000, mcmc_keep=3000, mcmc_thin=30,
        noise_levels=[0.1, 0.25, 0.5, 1.0], misspec_paths=150000, exotic_post=80,
        exotic_paths=20000, showcase_chains=4,
    ),
    "paper": dict(
        n_train={"heston": 40000, "bates": 60000, "rbergomi": 30000},
        n_val={"heston": 2000, "bates": 2000, "rbergomi": 1000},
        n_err={"heston": 5000, "bates": 5000, "rbergomi": 2500},
        n_pool={"heston": 12000, "bates": 12000, "rbergomi": 6000},
        n_shift={"heston": 3000, "bates": 3000, "rbergomi": 1500},
        rb_paths_train=2000, rb_paths_hf=8000, rb_spy=250,
        hidden=[160, 160, 160, 160], epochs=400, batch=256, lr=2e-3, seeds=5,
        n_cal=5000, cp_repeats=500,
        n_point_targets=30, mcmc_D=120, mcmc_burn=3000, mcmc_keep=4000, mcmc_thin=40,
        noise_levels=[0.1, 0.25, 0.5, 1.0], misspec_paths=400000, exotic_post=200,
        exotic_paths=40000, showcase_chains=4,
    ),
}

LOGK = np.round(np.linspace(-0.4, 0.3, 9), 6)
KGRID = np.exp(LOGK)
TGRID = np.array([0.04, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0])
NT, NK = len(TGRID), len(KGRID)
H0_SPREAD = 0.0025


def half_spread(logk=LOGK, T=TGRID):
    kk, TT = np.meshgrid(logk, T)
    return H0_SPREAD * (1.0 + 4.0 * np.abs(kk)) * (1.0 + 0.02 / TT)


W_SPREAD = half_spread()

MODELS = {
    "heston": dict(names=["v0", "kappa", "theta", "xi", "rho"],
                   tex=[r"$v_0$", r"$\kappa$", r"$\bar v$", r"$\xi$", r"$\rho$"],
                   lo=np.array([0.01, 0.5, 0.01, 0.1, -0.95]),
                   hi=np.array([0.16, 5.0, 0.16, 2.0, -0.10]), exact=True,
                   log=np.array([False] * 5)),
    "bates": dict(names=["v0", "kappa", "theta", "xi", "rho", "lamJ", "muJ", "delJ"],
                  tex=[r"$v_0$", r"$\kappa$", r"$\bar v$", r"$\xi$", r"$\rho$", r"$\lambda_J$", r"$\mu_J$", r"$\delta_J$"],
                  lo=np.array([0.01, 0.5, 0.01, 0.1, -0.95, 0.0, -0.60, 0.01]),
                  hi=np.array([0.16, 5.0, 0.16, 2.0, -0.10, 1.0, 0.05, 0.50]), exact=True,
                  log=np.array([False] * 8)),
    "rbergomi": dict(names=["xi0", "xiinf", "lamxi", "eta", "rho", "H"],
                     tex=[r"$\xi_0$", r"$\xi_\infty$", r"$\lambda_\xi$", r"$\eta$", r"$\rho$", r"$H$"],
                     lo=np.array([0.005, 0.01, 0.3, 0.5, -0.99, 0.04]),
                     hi=np.array([0.16, 0.16, 6.0, 4.0, -0.20, 0.45]), exact=False,
                     log=np.array([False, False, True, False, False, True])),
}
MODEL_LABEL = {"heston": "Heston", "bates": "Bates", "rbergomi": "rough Bergomi"}
ARCHS = ["iv", "ivpen", "cons"]
ARCH_LABEL = {"iv": "IV-MLP (deep-calibration baseline)", "ivpen": "IV-MLP + soft no-arb penalty",
              "cons": "Constructive arbitrage-free (ours)"}
ARCH_SHORT = {"iv": "IV-MLP", "ivpen": "IV-MLP+pen", "cons": "CSC (ours)"}
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]

SHIFTS = {
    "heston": {"concentrated": (np.array([-0.4, 0.0, -0.3, 0.0, 0.4]), 0.35),
               "hard": (np.array([-0.8, -0.8, -0.5, 0.8, -0.8]), 0.35)},
    "bates": {"concentrated": (np.array([-0.4, 0.0, -0.3, 0.0, 0.4, -0.4, 0.3, -0.3]), 0.40),
              "hard": (np.array([-0.8, -0.8, -0.5, 0.8, -0.8, 0.8, -0.8, 0.6]), 0.40)},
    "rbergomi": {"concentrated": (np.array([-0.5, -0.4, 0.0, 0.0, -0.3, -0.5]), 0.35),
                 "hard": (np.array([-0.7, -0.3, 0.3, 0.7, -0.75, -0.9]), 0.30)},
}


class Logger:
    def __init__(self, path):
        self.f = open(path, "a")
        self.t0 = time.time()

    def __call__(self, *a):
        s = "[%7.1fs] " % (time.time() - self.t0) + " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n"); self.f.flush()


LOG = None


def to_u(theta, model):
    m = MODELS[model]; th = np.asarray(theta, float)
    lin = (th - m["lo"]) / (m["hi"] - m["lo"])
    lg = (np.log(np.maximum(th, 1e-300)) - np.log(m["lo"])) / (np.log(m["hi"]) - np.log(m["lo"])) if m["log"].any() else lin
    return np.where(m["log"], lg, lin)


def from_u(u, model):
    m = MODELS[model]; u = np.asarray(u, float)
    lin = m["lo"] + u * (m["hi"] - m["lo"])
    lg = np.exp(np.log(m["lo"]) + u * (np.log(m["hi"]) - np.log(m["lo"]))) if m["log"].any() else lin
    return np.where(m["log"], lg, lin)


def to_x(theta, model):
    return 2.0 * to_u(theta, model) - 1.0


def to_theta(x, model):
    return from_u((np.asarray(x) + 1.0) * 0.5, model)


def sample_prior(model, n, rng, sobol=False):
    d = len(MODELS[model]["names"])
    if sobol:
        from scipy.stats import qmc
        s = qmc.Sobol(d, scramble=True, seed=int(rng.integers(1 << 31)))
        u = s.random(n)
    else:
        u = rng.random((n, d))
    return from_u(u, model)


def sample_shift(model, scen, n, rng):
    mu, sd = SHIFTS[model][scen]
    out = []
    while sum(len(o) for o in out) < n:
        z = mu + sd * rng.standard_normal((4 * n, len(mu)))
        out.append(z[np.all(np.abs(z) <= 1, 1)])
    return to_theta(np.concatenate(out)[:n], model)


def shift_logdensity(model, scen, theta):
    mu, sd = SHIFTS[model][scen]
    x = to_x(theta, model)
    return -0.5 * np.sum((x - mu) ** 2, -1) / sd ** 2


def bs_call(K, T, sig):
    sw = sig * np.sqrt(T)
    sw = np.maximum(sw, 1e-12)
    d1 = (-np.log(K) + 0.5 * sw * sw) / sw
    return ndtr(d1) - K * ndtr(d1 - sw)


def bs_vega(K, T, sig):
    sw = np.maximum(sig * np.sqrt(T), 1e-12)
    d1 = (-np.log(K) + 0.5 * sw * sw) / sw
    return np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) * np.sqrt(T)


def implied_vol(c, K, T, iters=60, init=None):
    c, K, T = np.broadcast_arrays(np.asarray(c, float), np.asarray(K, float), np.asarray(T, float))
    intr = np.maximum(1 - K, 0)
    valid = (c > intr + 1e-14) & (c < 1 - 1e-14)
    lo = np.full(c.shape, 1e-4); hi = np.full(c.shape, 5.0)
    sig = np.full(c.shape, 0.25) if init is None else np.clip(np.broadcast_to(init, c.shape), 2e-4, 4.9).copy()
    for _ in range(iters):
        p = bs_call(K, T, sig)
        f = p - c
        lo = np.where(f < 0, sig, lo); hi = np.where(f > 0, sig, hi)
        v = bs_vega(K, T, sig)
        nxt = sig - f / np.maximum(v, 1e-300)
        bad = (nxt <= lo) | (nxt >= hi) | ~np.isfinite(nxt) | (v < 1e-10)
        nxt = np.where(bad, 0.5 * (lo + hi), nxt)
        step = np.abs(nxt - sig)
        sig = nxt
        if not np.any(valid & (step > 1e-11)):
            break
    return np.where(valid, sig, np.nan)


KK = np.broadcast_to(KGRID[None, :], (NT, NK))
TT = np.broadcast_to(TGRID[:, None], (NT, NK))


def prices_to_iv(c, init=None):
    return implied_vol(c, KK, TT, init=init)


def iv_to_prices(iv):
    return bs_call(KK, TT, iv)


def build_constraints():
    K = np.concatenate([[0.0], KGRID]); dK = np.diff(K)
    rows, b, kind = [], [], []
    idx = lambda j, i: j * NK + i
    for j in range(NT):
        r = np.zeros(NT * NK); r[idx(j, 0)] = 1 / dK[0]; rows.append(r); b.append(1 - 1 / dK[0]); kind.append("spread")
        for i in range(NK - 1):
            r = np.zeros(NT * NK); bb = 0.0
            r[idx(j, i + 1)] += 1 / dK[i + 1]; r[idx(j, i)] -= 1 / dK[i + 1]
            r[idx(j, i)] -= 1 / dK[i]
            if i >= 1:
                r[idx(j, i - 1)] += 1 / dK[i]
            else:
                bb += 1 / dK[i]
            rows.append(r); b.append(bb); kind.append("butterfly")
        r = np.zeros(NT * NK); r[idx(j, NK - 2)] = 1; r[idx(j, NK - 1)] = -1; rows.append(r); b.append(0.0); kind.append("spread")
        r = np.zeros(NT * NK); r[idx(j, NK - 1)] = 1; rows.append(r); b.append(0.0); kind.append("bound")
    for j in range(NT - 1):
        for i in range(NK):
            r = np.zeros(NT * NK); r[idx(j + 1, i)] = 1; r[idx(j, i)] = -1; rows.append(r); b.append(0.0); kind.append("calendar")
    return np.array(rows), np.array(b), np.array(kind)


A_CON, B_CON, KIND_CON = build_constraints()


def arbitrage_report(c, tol=1e-10):
    v = c.reshape(len(c), -1) @ A_CON.T + B_CON
    bad = v < -tol
    out = {"surfaces_with_violation": float(bad.any(1).mean()),
           "constraint_violation_rate": float(bad.mean())}
    for k in ["butterfly", "calendar", "spread", "bound"]:
        sel = KIND_CON == k
        out["surf_viol_" + k] = float(bad[:, sel].any(1).mean())
    return out


_GLX, _GLW = leggauss(256)
_x01 = (_GLX + 1) / 2
U_NODES = 500.0 * _x01 ** 2
U_W = 500.0 * 2 * _x01 * _GLW / 2
_LEWIS_E = (np.exp(-1j * U_NODES[None, :] * LOGK[:, None]) * (U_W / (U_NODES ** 2 + 0.25))[None, :]).T


def heston_cf(u, T, v0, ka, th, xi, rho):
    iu = 1j * u
    b = ka - rho * xi * iu
    d = np.sqrt(b * b + xi * xi * (iu + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = ka * th / xi ** 2 * ((b - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / xi ** 2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def bates_cf(u, T, v0, ka, th, xi, rho, lam, mu, de):
    kbar = np.exp(mu + 0.5 * de * de) - 1
    jump = lam * T * (np.exp(1j * u * mu - 0.5 * de * de * u * u) - 1 - 1j * u * kbar)
    return heston_cf(u, T, v0, ka, th, xi, rho) * np.exp(jump)


def lewis_prices(theta, model):
    th = np.atleast_2d(theta)
    out = np.empty((len(th), NT, NK))
    u = (U_NODES - 0.5j)[None, None, :]
    T = TGRID[None, :, None]
    for s in range(0, len(th), 256):
        p = [th[s:s + 256, i][:, None, None] for i in range(th.shape[1])]
        phi = heston_cf(u, T, *p) if model == "heston" else bates_cf(u, T, *p)
        I = (phi @ _LEWIS_E).real
        out[s:s + 256] = 1 - np.sqrt(KGRID)[None, None, :] / np.pi * I
    return out


def rbergomi_prices(theta, paths=2000, spy=250, seed=0, return_se=False):
    th = np.atleast_2d(theta)
    out = np.empty((len(th), NT, NK)); se = np.empty_like(out)
    n = int(round(TGRID.max() * spy)); dt = 1.0 / spy
    tidx = np.round(TGRID * spy).astype(int) - 1
    t = np.arange(n + 1) * dt
    m = 1 << int(np.ceil(np.log2(2 * n + 1)))
    for b in range(len(th)):
        xi0, xiinf, lamxi, eta, rho, H = th[b]
        xit = xiinf + (xi0 - xiinf) * np.exp(-lamxi * t)
        EIv = np.cumsum(xit[:-1])[tidx] * dt
        rng = np.random.default_rng([seed, b])
        a = H - 0.5
        cov = np.array([[dt, dt ** (a + 1) / (a + 1)], [dt ** (a + 1) / (a + 1), dt ** (2 * a + 1) / (2 * a + 1)]])
        L = np.linalg.cholesky(cov + 1e-14 * np.eye(2))
        half = paths // 2
        Z = rng.standard_normal((half, n, 2)); Z = np.concatenate([Z, -Z], 0)
        dW = Z @ L.T
        X = dW[:, :, 0]
        kk = np.arange(2, n + 1)
        bk = ((kk ** (a + 1) - (kk - 1) ** (a + 1)) / (a + 1)) ** (1 / a)
        Gam = np.zeros(n + 1); Gam[2:] = (bk * dt) ** a
        conv = np.fft.irfft(np.fft.rfft(X, m, axis=1) * np.fft.rfft(Gam, m)[None], m, axis=1)[:, :n + 1]
        Y = np.zeros((X.shape[0], n + 1)); Y[:, 1:] = conv[:, 1:n + 1] + dW[:, :, 1]
        v = xit[None] * np.exp(eta * np.sqrt(2 * H) * Y - 0.5 * eta ** 2 * t[None] ** (2 * H))
        vl = v[:, :-1]
        I1 = np.cumsum(np.sqrt(vl) * X, 1)[:, tidx]
        Iv = np.cumsum(vl, 1)[:, tidx] * dt
        S1 = np.exp(rho * I1 - 0.5 * rho ** 2 * Iv)
        Q = (1 - rho ** 2) * Iv
        sw = np.sqrt(np.maximum(Q, 1e-300))[:, :, None]
        d1 = (np.log(S1[:, :, None] / KGRID[None, None, :]) + 0.5 * sw * sw) / sw
        pay = S1[:, :, None] * ndtr(d1) - KGRID[None, None, :] * ndtr(d1 - sw)
        C = np.stack([np.broadcast_to((S1 - 1)[:, :, None], pay.shape),
                      np.broadcast_to((Iv / EIv[None, :] - 1)[:, :, None], pay.shape)], -1)
        Cm = C - C.mean(0); pm = pay - pay.mean(0)
        XtX = np.einsum("pabi,pabj->abij", Cm, Cm); Xty = np.einsum("pabi,pab->abi", Cm, pm)
        beta = np.linalg.solve(XtX + 1e-12 * np.eye(2), Xty[..., None])[..., 0]
        pay = pay - np.einsum("pabi,abi->pab", C, beta)
        out[b] = pay.mean(0)
        if return_se:
            pr = 0.5 * (pay[:half] + pay[half:])
            se[b] = pr.std(0, ddof=1) / np.sqrt(half)
    return (out, se) if return_se else out


def _rb_chunk(args):
    th, paths, spy, seed, off = args
    p, s = rbergomi_prices(th, paths, spy, seed=seed + off, return_se=True)
    return p, s


def price_model(model, theta, cfg=None, hf=False, seed=0, workers=1, return_se=False):
    theta = np.atleast_2d(theta)
    if model in ("heston", "bates"):
        p = lewis_prices(theta, model)
        return (p, np.zeros_like(p)) if return_se else p
    paths = cfg["rb_paths_hf"] if hf else cfg["rb_paths_train"]
    spy = cfg["rb_spy"]
    chunks = [(theta[i:i + 25], paths, spy, seed, i * 7919) for i in range(0, len(theta), 25)]
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_rb_chunk, chunks))
    else:
        res = [_rb_chunk(c) for c in chunks]
    p = np.concatenate([r[0] for r in res]); s = np.concatenate([r[1] for r in res])
    return (p, s) if return_se else p

TV_MIN = 1e-5


def make_split(model, kind, n, cfg, seed, workers, shift=None):
    rng = np.random.default_rng(seed)
    if shift is not None:
        theta = sample_shift(model, shift, n, rng)
    else:
        theta = sample_prior(model, n, rng, sobol=(kind == "train"))
    hf = kind not in ("train", "val")
    t0 = time.time()
    c, se = price_model(model, theta, cfg, hf=hf, seed=seed, workers=workers, return_se=True)
    secs = time.time() - t0
    iv = prices_to_iv(c)
    return dict(theta=theta, c=c, se=se, iv=iv, secs=secs, hf=hf)


def load_or_make_data(model, cfg, out, workers, force=False):
    path = os.path.join(out, "data", f"{model}.npz")
    if os.path.exists(path) and not force:
        z = np.load(path, allow_pickle=True)
        return z["data"].item()
    LOG(f"[data] generating {model} ...")
    base = {"heston": 100, "bates": 200, "rbergomi": 300}[model]
    D = {}
    for j, (kind, nkey) in enumerate([("train", "n_train"), ("val", "n_val"), ("err", "n_err"), ("pool", "n_pool")]):
        D[kind] = make_split(model, kind, cfg[nkey][model], cfg, base + j, workers)
        LOG(f"[data] {model}/{kind}: n={cfg[nkey][model]}  {D[kind]['secs']:.1f}s")
    for j, sc in enumerate(["concentrated", "hard"]):
        D["shift_" + sc] = make_split(model, "shift", cfg["n_shift"][model], cfg, base + 10 + j, workers, shift=sc)
        LOG(f"[data] {model}/shift_{sc}: {D['shift_'+sc]['secs']:.1f}s")
    th1 = D["pool"]["theta"][:5]
    t0 = time.time()
    for i in range(len(th1)):
        prices_to_iv(price_model(model, th1[i:i + 1], cfg, hf=True, seed=1)[0])
    D["t_exact_single"] = (time.time() - t0) / len(th1)
    tv = D["train"]["c"] - np.maximum(1 - KK, 0)
    ok = (tv > TV_MIN) & np.isfinite(D["train"]["iv"])
    D["G"] = ok.mean(0) >= 0.99
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, data=np.array(D, dtype=object))
    return D


def valid_rows(split, G):
    return np.all(np.isfinite(split["iv"][:, G]), 1)


def silu(z):
    s = expit(z); return z * s, s


class MLP:
    def __init__(self, sizes, rng):
        self.W, self.b = [], []
        for fi, fo in zip(sizes[:-1], sizes[1:]):
            self.W.append(rng.normal(0, np.sqrt(2.0 / (fi + fo)), (fi, fo)))
            self.b.append(np.zeros(fo))
        self.W[-1] *= 0.1

    def params(self):
        return self.W + self.b

    def forward(self, x, keep=False):
        h = x; cache = []
        for l in range(len(self.W)):
            z = h @ self.W[l] + self.b[l]
            if l < len(self.W) - 1:
                a, s = silu(z)
                if keep: cache.append((h, z, s))
                h = a
            else:
                if keep: cache.append((h, None, None))
                h = z
        self._cache = cache
        return h

    def backward(self, g):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            h, z, s = self._cache[l]
            if z is not None:
                g = g * (s * (1 + z * (1 - s)))
            gW[l] = h.T @ g; gb[l] = g.sum(0)
            if l > 0:
                g = g @ self.W[l].T
        return gW + gb


class Adam:
    def __init__(self, params, lr):
        self.p = params; self.lr = lr; self.t = 0
        self.m = [np.zeros_like(p) for p in params]; self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, lr):
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


_DK = np.diff(np.concatenate([[0.0], KGRID]))
EPS_C = 1e-9
T_MIN = 1e-9


def cons_forward(ct):
    B = ct.shape[0]
    cp = np.concatenate([np.ones((B, NT, 1)), ct[..., :-1]], -1)
    tr = (cp - ct) / _DK
    tc = np.clip(tr, T_MIN, 1.0)
    clipmask = (tr > T_MIN) & (tr < 1.0)
    t = np.minimum.accumulate(tc, axis=-1)
    arg = np.zeros(t.shape, int); cur = np.zeros(t.shape[:-1], int); run = tc[..., 0].copy()
    for l in range(1, NK):
        nm_ = tc[..., l] < run
        cur = np.where(nm_, l, cur); run = np.where(nm_, tc[..., l], run); arg[..., l] = cur
    A = (t * _DK).sum(-1)
    act = A > (1 - EPS_C)
    gam = np.where(act, (1 - EPS_C) / A, 1.0)
    cum = np.cumsum(t * _DK, -1)
    ch = 1 - gam[..., None] * cum
    c = ch.copy(); sel = np.ones(ch.shape, bool)
    for j in range(1, NT):
        sel[:, j] = ch[:, j] >= c[:, j - 1]
        c[:, j] = np.where(sel[:, j], ch[:, j], c[:, j - 1])
    return c, (clipmask, arg, A, act, gam, cum, sel, t)


def cons_backward(G, cache):
    clipmask, arg, A, act, gam, cum, sel, t = cache
    dch = np.zeros_like(G); carry = np.zeros_like(G[:, 0])
    for j in range(NT - 1, 0, -1):
        gj = G[:, j] + carry
        dch[:, j] = gj * sel[:, j]
        carry = gj * (~sel[:, j])
    dch[:, 0] = G[:, 0] + carry
    dgam = -(dch * cum).sum(-1)
    dcum = -gam[..., None] * dch
    dt = np.cumsum(dcum[..., ::-1], -1)[..., ::-1] * _DK
    dA = np.where(act, -dgam * gam / A, 0.0)
    dt = dt + dA[..., None] * _DK
    ar = np.arange(NK)
    dtc = np.zeros_like(dt)
    for l in range(NK):
        dtc += (arg[..., l][..., None] == ar) * dt[..., l][..., None]
    dtr = dtc * clipmask
    dct = -dtr / _DK
    dct[..., :-1] += dtr[..., 1:] / _DK[1:]
    return dct


class Surrogate:
    def __init__(self, arch, model, hidden, stats, seed, lam_pen=10.0):
        self.arch, self.model, self.stats, self.lam = arch, model, stats, lam_pen
        d = len(MODELS[model]["names"])
        rng = np.random.default_rng(seed)
        self.net = MLP([d] + hidden + [NT * NK], rng)

    def raw(self, x, keep=False):
        return self.net.forward(x, keep)

    def _cand(self, x):
        r = self.raw(x)
        return np.maximum(self.stats["iv_mu"] + self.stats["iv_sd"] * r.reshape(len(x), NT, NK), 1e-4)

    def prices(self, x):
        iv = self._cand(x); c = bs_call(KK, TT, iv)
        return cons_forward(c)[0] if self.arch == "cons" else c

    def ivs(self, x):
        iv = self._cand(x)
        if self.arch == "cons":
            return prices_to_iv(cons_forward(bs_call(KK, TT, iv))[0], init=iv)
        return iv

    def loss_grad(self, x, c_ref, iv_ref, mask):
        B = len(x)
        r = self.raw(x, keep=True)
        sd = self.stats["iv_sd"]
        nm = mask.sum()
        if self.arch == "cons":
            ivt = self.stats["iv_mu"] + sd * r.reshape(B, NT, NK)
            ivc = np.maximum(ivt, 1e-4)
            ct = bs_call(KK, TT, ivc)
            c, cache = cons_forward(ct)
            ivp = prices_to_iv(c, init=ivc)
            bad = ~np.isfinite(ivp)
            ivp = np.where(bad, 1e-3, ivp)
            vg = np.maximum(bs_vega(KK, TT, ivp), 1e-6)
            e = np.where(mask, (ivp - np.nan_to_num(iv_ref)) / sd, 0.0)
            loss = (e ** 2).sum() / nm
            Gc = np.where(bad & mask, -1.0 / nm, 2 * e / sd / vg / nm)
            dct = cons_backward(Gc, cache)
            draw = (dct * bs_vega(KK, TT, ivc) * (ivt > 1e-4) * sd).reshape(B, -1)
        else:
            iv = self.stats["iv_mu"] + self.stats["iv_sd"] * r.reshape(B, NT, NK)
            e = np.where(mask, (iv - np.nan_to_num(iv_ref)) / sd, 0.0)
            loss = (e ** 2).sum() / nm
            div = 2 * e / sd / nm
            if self.arch == "ivpen":
                ivc = np.maximum(iv, 1e-4)
                c = bs_call(KK, TT, ivc)
                v = (c.reshape(B, -1) @ A_CON.T + B_CON) / self.stats["con_scale"]
                viol = np.maximum(-v, 0)
                loss = loss + self.lam * (viol ** 2).sum() / B
                dc = ((-2 * self.lam * viol / B) / self.stats["con_scale"]) @ A_CON
                div = div + dc.reshape(B, NT, NK) * bs_vega(KK, TT, ivc) * (iv > 1e-4)
            draw = (div * sd).reshape(B, -1)
        grads = self.net.backward(draw)
        return loss, grads

    def get_state(self):
        return [p.copy() for p in self.net.params()]

    def set_state(self, st):
        for p, s in zip(self.net.params(), st):
            p[...] = s


def train_stats(D, G):
    tr = D["train"]; ok = valid_rows(tr, G)
    iv = tr["iv"][ok]
    stats = dict(iv_mu=np.nanmean(iv, 0), iv_sd=np.nanstd(iv, 0) + 1e-4, c_mean=tr["c"][ok].mean(0))
    stats["iv_mu"] = np.nan_to_num(stats["iv_mu"], nan=0.2); stats["iv_sd"] = np.nan_to_num(stats["iv_sd"], nan=0.05)
    vg = np.nanmean(bs_vega(KK, TT, iv), 0)
    nat = np.abs(A_CON) @ (np.nan_to_num(vg, nan=1e-3) * stats["iv_sd"]).ravel()
    stats["con_scale"] = np.maximum(nat, 1e-8)
    return stats


def train_surrogate(arch, model, D, cfg, seed, stats):
    G = D["G"]
    tr, va = D["train"], D["val"]
    oktr, okva = valid_rows(tr, G), valid_rows(va, G)
    Xtr, Xva = to_x(tr["theta"][oktr], model), to_x(va["theta"][okva], model)
    Mtr = np.broadcast_to(G, tr["iv"][oktr].shape) & np.isfinite(tr["iv"][oktr])
    Mva = np.broadcast_to(G, va["iv"][okva].shape) & np.isfinite(va["iv"][okva])
    sur = Surrogate(arch, model, cfg["hidden"], stats, seed)
    opt = Adam(sur.net.params(), cfg["lr"])
    rng = np.random.default_rng(seed + 12345)
    n = len(Xtr); bs = cfg["batch"]; steps = cfg["epochs"] * int(np.ceil(n / bs)); it = 0
    best, best_state, hist = np.inf, None, []
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            lr = 1e-5 + 0.5 * (cfg["lr"] - 1e-5) * (1 + math.cos(math.pi * it / steps)); it += 1
            loss, g = sur.loss_grad(Xtr[idx], tr["c"][oktr][idx], tr["iv"][oktr][idx], Mtr[idx])
            opt.step(g, lr)
        vl, _ = sur.loss_grad(Xva, va["c"][okva], va["iv"][okva], Mva)
        hist.append(vl)
        if vl < best:
            best, best_state = vl, sur.get_state()
    sur.set_state(best_state)
    return sur, dict(train_secs=time.time() - t0, val_hist=hist, best_val=best)


class Ensemble:

    def __init__(self, members):
        self.m = members; self.arch = members[0].arch; self.model = members[0].model

    def prices_and_iv(self, x, return_members=False):
        if self.arch == "cons":
            P = np.stack([s.prices(x) for s in self.m])
            c = P.mean(0); iv = prices_to_iv(c)
            if return_members:
                ivm = np.stack([prices_to_iv(p) for p in P]); return c, iv, ivm
            return c, iv
        IV = np.stack([s.ivs(x) for s in self.m])
        iv = IV.mean(0); c = bs_call(KK, TT, iv)
        return (c, iv, IV) if return_members else (c, iv)

def sup_scores(iv_pred, iv_ref, G):
    e = np.abs(iv_pred - iv_ref) / W_SPREAD
    e = np.where(G, e, 0.0)
    e = np.where(np.isfinite(e), e, 1e3)
    return e.reshape(len(e), -1).max(1)


def cp_quantile(s, alpha):
    n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(s)[k - 1]


def weighted_cp_threshold(s_cal, logw_cal, logw_test, alpha):
    o = np.argsort(s_cal); s = s_cal[o]; lw = logw_cal[o]
    m = max(lw.max(), np.max(logw_test))
    w = np.exp(lw - m); wt = np.exp(logw_test - m)
    cw = np.cumsum(w); W = cw[-1]
    target = (1 - alpha) * (W + wt)
    k = np.searchsorted(cw, target, side="left")
    return np.where(k < len(s), s[np.minimum(k, len(s) - 1)], np.inf)


class ErrModel:

    def __init__(self, seed=0):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, min_samples_leaf=20,
                                               l2_regularization=1e-3, random_state=seed)

    def fit(self, x, s):
        self.m.fit(x, np.log(s + 1e-3)); return self

    def __call__(self, x):
        return np.exp(self.m.predict(x))


def ens_scale(ivm, G):
    sd = np.nanstd(ivm, 0) / W_SPREAD
    sd = np.where(G, sd, 0.0)
    return sd.reshape(len(sd), -1).max(1) + 1e-3


class Certified:
    def __init__(self, model, ens, errm, G, s_cal, u_cal, x_cal, alpha=0.1, pw_q68=None):
        self.model, self.ens, self.errm, self.G = model, ens, errm, G
        self.s_cal, self.u_cal, self.x_cal = s_cal, u_cal, x_cal
        self.alpha = alpha
        self.q = cp_quantile(s_cal / u_cal, alpha)
        self.pw_q68 = pw_q68

    def predict(self, theta):
        x = to_x(np.atleast_2d(theta), self.model)
        c, iv = self.ens.prices_and_iv(x)
        return c, iv

    def cert(self, theta, alpha=None, shift=None):
        x = to_x(np.atleast_2d(theta), self.model); u = self.errm(x)
        if shift is None:
            q = self.q if alpha is None else cp_quantile(self.s_cal / self.u_cal, alpha)
            return q * u
        a = self.alpha if alpha is None else alpha
        lw_cal = shift_logdensity(self.model, shift, to_theta(self.x_cal, self.model))
        lw_t = shift_logdensity(self.model, shift, np.atleast_2d(theta))
        return weighted_cp_threshold(self.s_cal / self.u_cal, lw_cal, lw_t, a) * u

    def struct_terms(self, theta):
        x = to_x(np.atleast_2d(theta), self.model)
        return self.errm(x), self.V, self.lam

    def pointwise_sd(self, theta):
        x = to_x(np.atleast_2d(theta), self.model); u = self.errm(x)
        return u[:, None, None] * self.pw_q68[None] * W_SPREAD[None]


def build_certified(model, ens, D, alpha=0.1, seed=0):
    G = D["G"]
    er = D["err"]; ok = valid_rows(er, G)
    xe = to_x(er["theta"][ok], model)
    _, ive = ens.prices_and_iv(xe)
    se = sup_scores(ive, er["iv"][ok], G)
    errm = ErrModel(seed).fit(xe, se)
    pool = D["pool"]; okp = valid_rows(pool, G)
    xp = to_x(pool["theta"][okp], model)
    _, ivp, ivm = ens.prices_and_iv(xp, return_members=True)
    sp = sup_scores(ivp, pool["iv"][okp], G)
    up = errm(xp)
    ue = ens_scale(ivm, G)
    pe = np.abs(ive - er["iv"][ok]) / (W_SPREAD[None] * errm(xe)[:, None, None])
    pw = np.nanquantile(np.where(G, pe, np.nan), 0.68, axis=0)
    pw = np.nan_to_num(pw, nan=np.nanmax(pw))
    E = ((ive - er["iv"][ok]) / errm(xe)[:, None, None])[:, G]
    E = np.nan_to_num(E)
    S0 = E.T @ E / len(E)
    lam, V = np.linalg.eigh(S0); lam, V = lam[::-1], V[:, ::-1]
    r = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.995) + 1); r = min(max(r, 3), 25)
    resid_diag = np.clip(np.diag(S0) - (V[:, :r] ** 2 * lam[:r]).sum(1), 0, None)
    return dict(xp=xp, ivp=ivp, ivm=ivm, sp=sp, up=up, ue=ue, theta_p=pool["theta"][okp],
                ref_p=pool["iv"][okp], errm=errm, pw=pw, se_e=se, xe=xe,
                V=V[:, :r], lam=lam[:r], resid_diag=resid_diag)


def exact_iv(model, theta, cfg, seed=777):
    c = price_model(model, np.atleast_2d(theta), cfg, hf=True, seed=seed)
    return prices_to_iv(c)


def ls_calibrate(fun_iv, y, G, x0, max_nfev=200, diff_step=None):
    cnt = [0]

    def res(x):
        cnt[0] += 1
        iv = fun_iv(x)
        r = ((iv - y) / W_SPREAD)[G]
        return np.where(np.isfinite(r), r, 50.0)
    sol = least_squares(res, x0, bounds=(-np.ones_like(x0), np.ones_like(x0)), method="trf",
                        max_nfev=max_nfev, diff_step=diff_step, x_scale=1.0)
    return sol.x, cnt[0], float(np.sqrt(np.mean(sol.fun ** 2)))


def z_to_theta(z, model):
    return from_u(expit(z), model)


def theta_to_z(theta, model):
    u = np.clip(to_u(theta, model), 1e-6, 1 - 1e-6)
    return np.log(u) - np.log1p(-u)


class LogPost:

    def __init__(self, model, y, sd_obs, G, kind, cert=None, cfg=None):
        self.model, self.y, self.sd, self.G, self.kind, self.cert, self.cfg = model, y, sd_obs, G, kind, cert, cfg
        self.calls = 0

    def resid(self, z, idx):
        th = z_to_theta(z, self.model)
        if self.kind == "exact":
            iv = exact_iv(self.model, th, self.cfg); self.calls += len(th); s2 = self.sd[idx] ** 2
        else:
            _, iv = self.cert.predict(th); s2 = self.sd[idx] ** 2
            if self.kind == "aware":
                s2 = s2 + self.cert.pointwise_sd(th) ** 2
        r = (iv - self.y[idx]) / np.sqrt(s2)
        r = np.where(np.isfinite(r), r, 50.0)
        return r[:, self.G]

    def __call__(self, z, idx):
        th = z_to_theta(z, self.model)
        u = expit(z)
        logjac = np.sum(np.log(u * (1 - u) + 1e-300), 1)
        if self.kind == "aware":
            _, iv = self.cert.predict(th)
            ut, V, lam = self.cert.struct_terms(th)
            sub = self.G[self.cert.G]
            V = V[sub]; rdiag = self.cert.resid_diag[sub]
            r = (iv - self.y[idx])[:, self.G]
            dg = self.sd[idx][:, self.G] ** 2 + (ut[:, None] ** 2) * rdiag[None]
            r = np.where(np.isfinite(r), r, 1.0)
            Rd = r / dg
            A_ = np.einsum("gk,bg,gl->bkl", V, 1.0 / dg, V)
            M = A_ + np.eye(len(lam))[None] / (ut[:, None, None] ** 2 * lam[None, None, :])
            b_ = Rd @ V
            sol = np.linalg.solve(M, b_[..., None])[..., 0]
            quad_ = (r * Rd).sum(1) - (b_ * sol).sum(1)
            _, ldM = np.linalg.slogdet(M)
            logdet = np.log(dg).sum(1) + ldM + np.log(ut[:, None] ** 2 * lam[None]).sum(1)
            ll = -0.5 * (quad_ + logdet)
            ll = np.where(np.isfinite(ll), ll, -np.inf)
            return ll + logjac
        if self.kind == "exact":
            iv = exact_iv(self.model, th, self.cfg); self.calls += len(th)
            s2 = self.sd[idx] ** 2
        else:
            _, iv = self.cert.predict(th)
            s2 = self.sd[idx] ** 2
            if self.kind == "aware":
                s2 = s2 + self.cert.pointwise_sd(th) ** 2
        r2 = (iv - self.y[idx]) ** 2 / s2 + np.log(s2)
        r2 = np.where(self.G, r2, 0.0)
        ll = -0.5 * r2.reshape(len(th), -1).sum(1)
        ll = np.where(np.isfinite(ll), ll, -np.inf)
        return ll + logjac


def laplace_cov(lp, z0, h=1e-4):
    D, p = z0.shape; idx = np.arange(D)
    r0 = lp.resid(z0, idx); J = np.zeros((D, r0.shape[1], p))
    for k in range(p):
        zk = z0.copy(); zk[:, k] += h
        J[:, :, k] = (lp.resid(zk, idx) - r0) / h
    H = np.einsum("dnk,dnl->dkl", J, J) + np.eye(p) * 1e-2
    C = np.linalg.inv(H)
    w, V = np.linalg.eigh(C); w = np.clip(w, 1e-10, 4.0)
    return np.einsum("dij,dj,dkj->dik", V, w, V)


def find_modes(lp, nstart=8, seed=0, tol=0.75, max_nfev=200):
    D = len(lp.y); p = len(MODELS[lp.model]["names"]); rng = np.random.default_rng(seed)
    from scipy.stats import qmc
    starts = theta_to_z(from_u(np.clip(qmc.Sobol(p, scramble=True, seed=seed).random(nstart), 0.03, 0.97), lp.model), lp.model)
    modes, best = [], np.zeros((D, p))
    for d in range(D):
        sols = []
        for s0 in starts:
            f = lambda z: lp.resid(z[None], [d])[0]
            try:
                r = least_squares(f, s0, method="trf", max_nfev=max_nfev, bounds=(-8 * np.ones(p), 8 * np.ones(p)))
                lpv = lp(r.x[None], [d])[0]
                if np.isfinite(lpv): sols.append((lpv, r.x))
            except Exception:
                pass
        sols.sort(key=lambda t: -t[0])
        keep = []
        for v, x in sols:
            if all(np.linalg.norm(x - k[1]) > tol for k in keep) and v > sols[0][0] - 50:
                keep.append((v, x))
        best[d] = keep[0][1]; modes.append(keep[:4])
    return modes, best


def mixture_from_modes(lp, modes, infl=1.5):
    D = len(modes); p = len(modes[0][0][1]); K = 4
    mu = np.zeros((D, K, p)); C = np.tile(np.eye(p), (D, K, 1, 1)); w = np.zeros((D, K))
    for k in range(K):
        zk = np.array([m[min(k, len(m) - 1)][1] for m in modes])
        Ck = laplace_cov(lp, zk) * infl ** 2
        mu[:, k] = zk; C[:, k] = Ck
        w[:, k] = [1.0 if k < len(m) else 0.0 for m in modes]
    w = w / w.sum(1, keepdims=True)
    return mu, C, w


def _mix_logpdf(z, mu, C, w):
    D, K, p = mu.shape
    L = np.linalg.cholesky(C)
    diff = z[:, None, :] - mu
    sol = np.linalg.solve(L, diff[..., None])[..., 0]
    lq = -0.5 * (sol ** 2).sum(-1) - np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1) - 0.5 * p * np.log(2 * np.pi)
    lq = lq + np.log(np.maximum(w, 1e-300))
    m = lq.max(1, keepdims=True)
    return (m + np.log(np.exp(lq - m).sum(1, keepdims=True)))[:, 0]


def _mix_sample(mu, C, w, rng):
    D, K, p = mu.shape
    k = np.array([rng.choice(K, p=w[d]) for d in range(D)])
    L = np.linalg.cholesky(C[np.arange(D), k])
    return mu[np.arange(D), k] + np.einsum("dij,dj->di", L, rng.standard_normal((D, p)))


def mcmc(lp1, z0, n_burn, n_keep, thin, rng, lp0=None, adapt=True, C0=None, mix=None, p_jump=0.15):
    D, p = z0.shape
    idx_all = np.arange(D)
    z = z0.copy(); l1 = lp1(z, idx_all)
    l0 = lp0(z, idx_all) if lp0 is not None else None
    C = np.tile(np.eye(p) * 0.01, (D, 1, 1)) if C0 is None else C0.copy(); logsc = np.full(D, np.log(2.38 ** 2 / p))
    hist = []; keep = []; acc_n = np.zeros(D); stage2 = 0; n_tot = n_burn + n_keep
    for it in range(n_tot):
        L = np.linalg.cholesky(C * np.exp(logsc)[:, None, None] + 1e-10 * np.eye(p))
        prop = z + np.einsum("dij,dj->di", L, rng.standard_normal((D, p)))
        corr = np.zeros(D)
        if mix is not None:
            jump = rng.random(D) < p_jump
            if jump.any():
                pj = _mix_sample(*mix, rng)
                prop[jump] = pj[jump]
                corr[jump] = (_mix_logpdf(z, *mix) - _mix_logpdf(pj, *mix))[jump]
        l1p = lp1(prop, idx_all)
        a1 = np.log(rng.random(D)) < (l1p - l1 + corr)
        acc = a1.copy()
        if lp0 is not None and a1.any():
            ii = np.where(a1)[0]; stage2 += len(ii)
            l0p = lp0(prop[ii], ii)
            a2 = np.log(rng.random(len(ii))) < (l0p - l0[ii]) - (l1p[ii] - l1[ii])
            acc[:] = False; acc[ii[a2]] = True
            l0[ii[a2]] = l0p[a2]
        z[acc] = prop[acc]; l1[acc] = l1p[acc]
        if it < n_burn:
            hist.append(z.copy())
            if adapt and it >= 200 and it % 100 == 0:
                H = np.stack(hist[it // 2:], 1)
                Hm = H - H.mean(1, keepdims=True)
                C = np.einsum("dni,dnj->dij", Hm, Hm) / (H.shape[1] - 1) + 1e-6 * np.eye(p)
            if adapt:
                logsc += (acc.astype(float) - 0.234) * 0.5 / np.sqrt(1 + it / 50)
        else:
            acc_n += acc
            if (it - n_burn) % thin == 0:
                keep.append(z.copy())
    return np.stack(keep, 1), acc_n / n_keep, stage2


def mcmc_da_local(post, z0, n_burn, n_keep, thin, rng, C0, mix=None, p_jump=0.15):
    D, p = z0.shape; idx = np.arange(D)
    def ll(iv, ii, z):
        r2 = np.where(post.G, (iv - post.y[ii]) ** 2 / post.sd[ii] ** 2, 0.0).reshape(len(ii), -1).sum(1)
        u = expit(z); lj = np.sum(np.log(u * (1 - u) + 1e-300), 1)
        out = -0.5 * r2 + lj
        return np.where(np.isfinite(out), out, -np.inf)
    sur = lambda z: post.cert.predict(z_to_theta(z, post.model))[1]
    ex = lambda z: exact_iv(post.model, z_to_theta(z, post.model), post.cfg)
    z = z0.copy(); ivx = ex(z); calls = D; ivs = sur(z); dl = ivx - ivs; l0 = ll(ivx, idx, z)
    C = C0.copy(); logsc = np.full(D, np.log(2.38 ** 2 / p)); hist = []; keep = []; acc_n = np.zeros(D); s1 = 0
    for it in range(n_burn + n_keep):
        L = np.linalg.cholesky(C * np.exp(logsc)[:, None, None] + 1e-10 * np.eye(p))
        prop = z + np.einsum("dij,dj->di", L, rng.standard_normal((D, p)))
        corr = np.zeros(D)
        if mix is not None:
            jump = rng.random(D) < p_jump
            if jump.any():
                pj = _mix_sample(*mix, rng); prop[jump] = pj[jump]
                corr[jump] = (_mix_logpdf(z, *mix) - _mix_logpdf(pj, *mix))[jump]
        ivsp = sur(prop)
        l1 = ll(ivsp + dl, idx, prop) + corr
        la1 = np.minimum(0.0, l1 - l0)
        a1 = np.log(rng.random(D)) < la1
        acc = np.zeros(D, bool)
        if a1.any():
            ii = np.where(a1)[0]; s1 += len(ii)
            ivpe = ex(prop[ii]); calls += len(ii)
            l0p = ll(ivpe, ii, prop[ii])
            dlp = ivpe - ivsp[ii]
            l1yx = ll(ivs[ii] + dlp, ii, z[ii])
            la1yx = np.minimum(0.0, l1yx - l0p - corr[ii])
            a2 = np.log(rng.random(len(ii))) < (l0p - l0[ii]) + la1yx - la1[ii] + corr[ii]
            jj = ii[a2]; acc[jj] = True
            z[jj] = prop[jj]; l0[jj] = l0p[a2]; ivs[jj] = ivsp[jj]; dl[jj] = dlp[a2]
        if it < n_burn:
            hist.append(z.copy())
            if it >= 200 and it % 100 == 0:
                H = np.stack(hist[it // 2:], 1); Hm = H - H.mean(1, keepdims=True)
                C = np.einsum("dni,dnj->dij", Hm, Hm) / (H.shape[1] - 1) + 1e-6 * np.eye(p)
            logsc += (acc.astype(float) - 0.234) * 0.5 / np.sqrt(1 + it / 50)
        else:
            acc_n += acc
            if (it - n_burn) % thin == 0:
                keep.append(z.copy())
    post.calls = calls
    return np.stack(keep, 1), acc_n / n_keep


def sbc_ranks(samples_theta, theta_true):
    return (samples_theta < theta_true[:, None, :]).sum(1)


def chi2_uniform_p(ranks, L, bins=10):
    edges = np.linspace(0, L + 1, bins + 1)
    h, _ = np.histogram(ranks, edges)
    return float(stats.chisquare(h).pvalue)


def ess_mean(S):
    D, L, p = S.shape; out = []
    for d in range(D):
        for j in range(p):
            x = S[d, :, j] - S[d, :, j].mean(); v = x.var()
            if v <= 0: out.append(1.0); continue
            ac = np.correlate(x, x, "full")[L - 1:] / (v * L)
            s_ = 0.0
            for k in range(1, L - 1, 2):
                pair = ac[k] + ac[k + 1]
                if pair <= 0: break
                s_ += pair
            out.append(L / (1 + 2 * s_))
    return float(np.mean(out))


def gelman_rhat(chains):
    m, n, p = chains.shape
    W = chains.var(1, ddof=1).mean(0); B = n * chains.mean(1).var(0, ddof=1)
    V = (n - 1) / n * W + B / n
    return np.sqrt(V / W)


EXO_T, EXO_B, EXO_T1 = 1.0, 0.80, 0.5


def exotics_heston_bates(theta, model, paths, seed, spy=250):
    rng = np.random.default_rng(seed)
    n = int(EXO_T * spy); dt = 1 / spy; i1 = int(EXO_T1 * spy)
    v0, ka, th, xi, rho = theta[:5]
    if model == "bates":
        lam, mu, de = theta[5:]; kbar = np.exp(mu + 0.5 * de * de) - 1
    x = np.zeros(paths); v = np.full(paths, v0); mn = np.zeros(paths); x1 = None
    for i in range(n):
        z1 = rng.standard_normal(paths); z2 = rho * z1 + np.sqrt(1 - rho * rho) * rng.standard_normal(paths)
        vp = np.maximum(v, 0)
        x += -0.5 * vp * dt + np.sqrt(vp * dt) * z1
        if model == "bates":
            N = rng.poisson(lam * dt, paths)
            x += N * mu + np.sqrt(N) * de * rng.standard_normal(paths) - lam * kbar * dt
        v += ka * (th - vp) * dt + xi * np.sqrt(vp * dt) * z2
        mn = np.minimum(mn, x)
        if i + 1 == i1: x1 = x.copy()
    S = np.exp(x)
    dop = np.maximum(1 - S, 0) * (mn > np.log(EXO_B))
    fs = np.maximum(np.exp(x - x1) - 1, 0)
    return np.array([dop.mean(), fs.mean(), np.maximum(S - 1, 0).mean()])


def exotics_rbergomi(theta, paths, seed, spy=250):
    rng = np.random.default_rng(seed)
    xi0, xiinf, lamxi, eta, rho, H = theta
    n = int(EXO_T * spy); dt = 1 / spy; i1 = int(EXO_T1 * spy); a = H - 0.5
    cov = np.array([[dt, dt ** (a + 1) / (a + 1)], [dt ** (a + 1) / (a + 1), dt ** (2 * a + 1) / (2 * a + 1)]])
    L = np.linalg.cholesky(cov + 1e-14 * np.eye(2))
    out = np.zeros(3); done = 0
    for s in range(0, paths, 4000):
        P = min(4000, paths - s)
        dW = rng.standard_normal((P, n, 2)) @ L.T; X = dW[:, :, 0]
        kk = np.arange(2, n + 1); bk = ((kk ** (a + 1) - (kk - 1) ** (a + 1)) / (a + 1)) ** (1 / a)
        Gam = np.zeros(n + 1); Gam[2:] = (bk * dt) ** a
        m = 1 << int(np.ceil(np.log2(2 * n + 1)))
        conv = np.fft.irfft(np.fft.rfft(X, m, axis=1) * np.fft.rfft(Gam, m)[None], m, axis=1)[:, :n + 1]
        Y = np.zeros((P, n + 1)); Y[:, 1:] = conv[:, 1:n + 1] + dW[:, :, 1]
        t = np.arange(n + 1) * dt
        xit = xiinf + (xi0 - xiinf) * np.exp(-lamxi * t)
        v = (xit[None] * np.exp(eta * np.sqrt(2 * H) * Y - 0.5 * eta ** 2 * t[None] ** (2 * H)))[:, :-1]
        dB = rho * X + np.sqrt(1 - rho * rho) * rng.standard_normal((P, n)) * np.sqrt(dt)
        x = np.cumsum(np.sqrt(v) * dB - 0.5 * v * dt, 1)
        S = np.exp(x[:, -1]); mn = x.min(1)
        dop = np.maximum(1 - S, 0) * (mn > np.log(EXO_B))
        fs = np.maximum(np.exp(x[:, -1] - x[:, i1 - 1]) - 1, 0)
        out += np.array([dop.sum(), fs.sum(), np.maximum(S - 1, 0).sum()]); done += P
    return out / done


def exotic_prices(model, theta, paths, seed):
    if model == "rbergomi":
        return exotics_rbergomi(theta, paths, seed)
    return exotics_heston_bates(theta, model, paths, seed)


def _exo_job(a):
    return exotic_prices(*a)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "figure.dpi": 110, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.family": "DejaVu Sans",
                     "figure.constrained_layout.use": True})
OUT = None
RES = {}


def save_table(df, name, caption=""):
    p = os.path.join(OUT, "tables", name)
    df.to_csv(p + ".csv", index=False)
    try:
        tex = df.to_latex(index=False, escape=False, float_format=lambda v: f"{v:.4g}", caption=caption, label="tab:" + name)
    except Exception:
        tex = df.to_string()
    open(p + ".tex", "w").write(tex)
    LOG(f"[table] {name}\n" + df.to_string(index=False))


def save_fig(fig, name):
    p = os.path.join(OUT, "figures", name)
    fig.savefig(p + ".png", bbox_inches="tight"); fig.savefig(p + ".pdf", bbox_inches="tight")
    plt.close(fig)
    LOG(f"[figure] {name}")


def fmt_pm(a):
    a = np.asarray(a, float)
    return f"{np.mean(a):.3g} ± {np.std(a):.2g}" if len(a) > 1 else f"{np.mean(a):.3g}"


def bp(x):
    return 1e4 * x


def _train_job(a):
    arch, model, D, cfg, seed, stats = a
    sur, inf = train_surrogate(arch, model, D, cfg, seed, stats)
    return sur.get_state(), inf


def get_surrogates(model, D, cfg, force=False, workers=1):
    G = D["G"]; stats = train_stats(D, G)
    out = {}; info = {}
    todo = [(arch, s) for arch in ARCHS for s in range(cfg["seeds"])
            if force or not os.path.exists(os.path.join(OUT, "models", f"{model}_{arch}_s{s}.npz"))]
    if todo and workers > 1:
        LOG(f"[train] {model}: training {len(todo)} networks on {workers} processes ...")
        Dl = {k: D[k] for k in ["train", "val", "G"]}
        from concurrent.futures import as_completed
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            futs = {ex.submit(_train_job, (a, model, Dl, cfg, 1000 * s + 7, stats)): (a, s) for a, s in todo}
            for fu in as_completed(futs):
                a, s = futs[fu]; st, inf = fu.result()
                np.savez(os.path.join(OUT, "models", f"{model}_{a}_s{s}.npz"), state=np.array(st, dtype=object), info=np.array(inf, dtype=object))
                LOG(f"[train] {model}/{a}/seed{s}: best val {inf['best_val']:.4g}  ({inf['train_secs']:.1f}s)")
    for arch in ARCHS:
        mem = []
        for s in range(cfg["seeds"]):
            path = os.path.join(OUT, "models", f"{model}_{arch}_s{s}.npz")
            sur = Surrogate(arch, model, cfg["hidden"], stats, seed=1000 * s + 7)
            if os.path.exists(path) and not force:
                z = np.load(path, allow_pickle=True)
                sur.set_state(list(z["state"])); inf = z["info"].item()
            else:
                sur, inf = train_surrogate(arch, model, D, cfg, 1000 * s + 7, stats)
                np.savez(path, state=np.array(sur.get_state(), dtype=object), info=np.array(inf, dtype=object))
                LOG(f"[train] {model}/{arch}/seed{s}: best val {inf['best_val']:.4g}  ({inf['train_secs']:.1f}s)")
            mem.append(sur); info[(arch, s)] = inf
        out[arch] = mem
    return out, info, stats


def lewis_single(K, T, theta, model):
    k = np.log(K); u = U_NODES - 0.5j
    phi = heston_cf(u, T, *theta) if model == "heston" else bates_cf(u, T, *theta)
    I = ((np.exp(-1j * U_NODES * k) * phi).real / (U_NODES ** 2 + 0.25) * U_W).sum()
    return 1 - np.sqrt(K) / np.pi * I


def E0_verification(data, cfg):
    from scipy.integrate import quad
    LOG("== E0 verification of reference pricers and Proposition 1")
    rows = []
    fo = 100 * lewis_single(1.0, 1.0, (0.0175, 1.5768, 0.0398, 0.5751, -0.5711), "heston")
    rows.append(["Heston FO-2008 benchmark (price x100)", f"{fo:.9f}", "5.785155450", f"{abs(fo-5.785155450):.1e}"])
    rng = np.random.default_rng(5); err = 0.0
    for model in ["heston", "bates"]:
        for _ in range(6):
            th = sample_prior(model, 1, rng)[0]
            c = lewis_prices(th[None], model)[0]
            for j in [0, 4, 7]:
                for i in [0, 4, 8]:
                    T, K = TGRID[j], KGRID[i]
                    cf = (lambda u: heston_cf(u, T, *th)) if model == "heston" else (lambda u: bates_cf(u, T, *th))
                    f = lambda u: (np.exp(-1j * u * np.log(K)) * cf(u - 0.5j)).real / (u * u + 0.25)
                    I, _ = quad(f, 0, np.inf, limit=400, epsabs=1e-13)
                    err = max(err, abs(c[j, i] - (1 - np.sqrt(K) / np.pi * I)))
    rows.append(["Lewis quadrature vs adaptive integration (max |price err|)", f"{err:.2e}", "< 1e-7", "pass" if err < 1e-7 else "check"])
    th = sample_prior("heston", 50, rng)
    thb = np.concatenate([th, np.zeros((50, 1)), np.full((50, 1), -0.1), np.full((50, 1), 0.1)], 1)
    dd = np.abs(lewis_prices(th, "heston") - lewis_prices(thb, "bates")).max()
    rows.append(["Bates with lambda_J=0 equals Heston (max |diff|)", f"{dd:.1e}", "0", "pass" if dd < 1e-12 else "check"])
    c = lewis_prices(th, "heston"); iv = prices_to_iv(c)
    rt = np.nanmax(np.abs(iv_to_prices(iv) - c))
    rows.append(["Implied-vol inversion round trip (max |price err|)", f"{rt:.1e}", "< 1e-12", "pass" if rt < 1e-12 else "check"])
    cfg2 = dict(cfg)
    c0 = rbergomi_prices(np.array([[0.04, 0.04, 1.0, 1e-8, -0.7, 0.2]]), cfg["rb_paths_hf"], cfg["rb_spy"], seed=3)[0]
    Gr = data["rbergomi"]["G"]
    e0 = np.nanmedian(np.abs(prices_to_iv(c0) - 0.2)[Gr]) * 1e4; e0m = np.nanmax(np.abs(prices_to_iv(c0) - 0.2)[Gr]) * 1e4
    rows.append(["rBergomi eta->0 vs Black-Scholes on G (median/max IV err, bp)", f"{e0:.1f} / {e0m:.1f}", "MC noise only", "info"])
    thm = np.array([[0.03, 0.045, 1.5, 1.9, -0.9, 0.07]])
    a = prices_to_iv(rbergomi_prices(thm, 4 * cfg["rb_paths_hf"], cfg["rb_spy"], seed=4)[0])
    b = prices_to_iv(rbergomi_prices(thm, 4 * cfg["rb_paths_hf"], 2 * cfg["rb_spy"], seed=4)[0])
    G = data["rbergomi"]["G"]
    disc = np.nanmax(np.abs(a - b)[G]) * 1e4; disc_med = np.nanmedian(np.abs(a - b)[G]) * 1e4
    rows.append([f"rBergomi time-step refinement {cfg['rb_spy']}->{2*cfg['rb_spy']}/yr at H=0.07 (median/max IV diff, bp)",
                 f"{disc_med:.1f} / {disc:.1f}", "small vs spread", "info"])
    pool = data["rbergomi"]["pool"]
    vg = bs_vega(KK, TT, pool["iv"])
    se_bp = np.nanmedian(np.where(G, pool["se"] / vg, np.nan)) * 1e4
    rows.append(["rBergomi high-fidelity label MC std. error (median, bp IV)", f"{se_bp:.1f}", "-", "info"])
    for nm, sp in [("training", data["rbergomi"]["train"]), ("high-fidelity", pool)]:
        ar = arbitrage_report(sp["c"], tol=1e-8)
        rows.append([f"rBergomi {nm} MC labels with >=1 static-arbitrage violation", f"{100*ar['surfaces_with_violation']:.2f}%", "-", "info"])
    rr = np.random.default_rng(0)
    cc, _ = cons_forward(rr.uniform(-0.5, 1.5, (50000, NT, NK))); vmin = (cc.reshape(len(cc), -1) @ A_CON.T + B_CON).min()
    rows.append(["Proposition 1: min constraint value, 50,000 arbitrary candidate surfaces", f"{vmin:.1e}", ">= -1e-12 (round-off)", "pass" if vmin > -1e-12 else "FAIL"])
    cc, _ = cons_forward(bs_call(KK, TT, rr.uniform(0.05, 0.8, (50000, NT, NK)))); vmin = (cc.reshape(len(cc), -1) @ A_CON.T + B_CON).min()
    rows.append(["Proposition 1: min constraint value, 50,000 random IV surfaces", f"{vmin:.1e}", ">= -1e-12 (round-off)", "pass" if vmin > -1e-12 else "FAIL"])
    cex = lewis_prices(sample_prior("heston", 500, rr), "heston"); idc = np.abs(cons_forward(cex)[0] - cex).max()
    rows.append(["Identity property: max change of R on exact Heston surfaces", f"{idc:.1e}", "quadrature error only", "pass" if idc < 1e-7 else "check"])
    for model in MODELS:
        rows.append([f"{MODEL_LABEL[model]}: grid points kept in liquid mask G", f"{int(data[model]['G'].sum())}/{NT*NK}", "-", "info"])
    df = pd.DataFrame(rows, columns=["Check", "Value", "Reference", "Status"])
    save_table(df, "T0_verification", "Verification of reference pricers and of Proposition 1.")
    RES["E0"] = {r[0]: r[1] for r in rows}


def E1_accuracy(data, surs, cfg):
    LOG("== E1/RQ1 accuracy and static-arbitrage violations")
    rows, per = [], {}
    for model in MODELS:
        D = data[model]; G = D["G"]
        for setname in ["pool", "shift_hard"]:
            sp = D[setname]; ok = valid_rows(sp, G); x = to_x(sp["theta"][ok], model); ref = sp["iv"][ok]
            for arch in ARCHS:
                mets = {k: [] for k in ["rmse", "p99", "sup", "viol8", "viol5", "bfly", "cal"]}
                for s in surs[model][arch]:
                    c = s.prices(x); iv = prices_to_iv(c) if arch == "cons" else s.ivs(x)
                    e = np.where(G, iv - ref, np.nan)
                    mets["rmse"].append(bp(np.sqrt(np.nanmean(e ** 2))))
                    mets["p99"].append(bp(np.nanquantile(np.abs(e), 0.99)))
                    mets["sup"].append(np.median(sup_scores(iv, ref, G)))
                    a8 = arbitrage_report(c, 1e-8); a5 = arbitrage_report(c, 1e-5)
                    mets["viol8"].append(100 * a8["surfaces_with_violation"]); mets["viol5"].append(100 * a5["surfaces_with_violation"])
                    mets["bfly"].append(100 * a8["surf_viol_butterfly"]); mets["cal"].append(100 * a8["surf_viol_calendar"])
                per[(model, setname, arch)] = mets
                rows.append([MODEL_LABEL[model], "prior test" if setname == "pool" else "shifted (hard)", ARCH_SHORT[arch],
                             fmt_pm(mets["rmse"]), fmt_pm(mets["p99"]), fmt_pm(mets["sup"]),
                             fmt_pm(mets["viol8"]), fmt_pm(mets["viol5"]), fmt_pm(mets["bfly"]), fmt_pm(mets["cal"])])
    df = pd.DataFrame(rows, columns=["Model", "Test set", "Surrogate", "IV RMSE (bp)", "99% |err| (bp)",
                                     "median sup-err (spreads)", "% surfaces w/ arb. (tol 1e-8)",
                                     "% surfaces w/ arb. (tol 1e-5)", "% butterfly", "% calendar"])
    save_table(df, "T2_accuracy_arbitrage", "Surrogate accuracy and static-arbitrage violations (mean ± sd over seeds).")
    RES["E1"] = {f"{k[0]}|{k[1]}|{k[2]}": {m: [float(np.mean(v)), float(np.std(v))] for m, v in d.items()} for k, d in per.items()}
    pt = {}
    for model in MODELS:
        D = data[model]; G = D["G"]; sp = D["pool"]; ok = valid_rows(sp, G); x = to_x(sp["theta"][ok], model)
        s_c = sup_scores(Ensemble(surs[model]["cons"]).prices_and_iv(x)[1], sp["iv"][ok], G)
        s_i = sup_scores(Ensemble(surs[model]["iv"]).prices_and_iv(x)[1], sp["iv"][ok], G)
        w = stats.wilcoxon(s_c, s_i)
        pt[model] = dict(median_cons=float(np.median(s_c)), median_iv=float(np.median(s_i)), p=float(w.pvalue))
    RES["E1_paired"] = pt
    LOG("[E1] paired Wilcoxon (ensemble sup-error, cons vs IV-MLP):", pt)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    for a_i, (metric, lab) in enumerate([("viol8", "% surfaces with static arbitrage"), ("rmse", "IV RMSE (bp)"), ("p99", "99th pct |IV err| (bp)")]):
        xs = np.arange(len(MODELS))
        for j, arch in enumerate(ARCHS):
            mu = [np.mean(per[(m, "pool", arch)][metric]) for m in MODELS]
            sd = [np.std(per[(m, "pool", arch)][metric]) for m in MODELS]
            ax[a_i].bar(xs + (j - 1) * 0.26, mu, 0.26, yerr=sd, color=OKABE[j], label=ARCH_SHORT[arch], capsize=2)
        ax[a_i].set_xticks(xs); ax[a_i].set_xticklabels([MODEL_LABEL[m] for m in MODELS]); ax[a_i].set_ylabel(lab)
    ax[0].legend(frameon=False)
    fig.suptitle("RQ1: arbitrage-freeness by construction (prior test set, mean ± sd over seeds)")
    save_fig(fig, "fig03_arbitrage_accuracy")
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.2))
    for j, model in enumerate(MODELS):
        D = data[model]; G = D["G"]; sp = D["pool"]; ok = valid_rows(sp, G)
        x = to_x(sp["theta"][ok][:1], model); ref = sp["iv"][ok][0]
        iv = Ensemble(surs[model]["cons"]).prices_and_iv(x)[1][0]
        for i, (jj, col) in enumerate([(0, OKABE[0]), (3, OKABE[1]), (7, OKABE[2])]):
            ax[0, j].plot(LOGK, ref[jj], "o", color=col, ms=3)
            ax[0, j].plot(LOGK, iv[jj], "-", color=col, label=f"T={TGRID[jj]}")
        ax[0, j].set_title(f"{MODEL_LABEL[model]}: reference (dots) vs CSC (lines)"); ax[0, j].set_xlabel("log-moneyness k")
        ax[0, j].legend(frameon=False)
        xa = to_x(sp["theta"][ok], model)
        ea = np.abs(Ensemble(surs[model]["cons"]).prices_and_iv(xa)[1] - sp["iv"][ok])
        mm = np.where(G, np.nanmedian(ea, 0) * 1e4, np.nan)
        im = ax[1, j].imshow(mm, aspect="auto", cmap="viridis", origin="lower")
        ax[1, j].set_yticks(range(NT)); ax[1, j].set_yticklabels(TGRID); ax[1, j].set_xticks(range(0, NK, 2))
        ax[1, j].set_xticklabels(np.round(LOGK[::2], 2)); ax[1, j].set_xlabel("log-moneyness k"); ax[1, j].set_ylabel("T")
        ax[1, j].set_title("median |IV error| (bp); white = outside G")
        plt.colorbar(im, ax=ax[1, j])
    save_fig(fig, "fig02_surfaces_errors")


def E2_conformal(data, surs, cfg):
    LOG("== E2/RQ2 validity of conformal certificates")
    rows, shift_rows, cond_rows = [], [], []
    CERT = {}
    alphas = [0.05, 0.1, 0.2] + ([0.01] if cfg["n_cal"] >= 2000 else [])
    for model in MODELS:
        D = data[model]; G = D["G"]
        ens = Ensemble(surs[model]["cons"])
        B = build_certified(model, ens, D)
        n = len(B["sp"]); ncal = min(cfg["n_cal"], n // 2)
        rng = np.random.default_rng(11)
        res = {}
        for r in range(cfg["cp_repeats"]):
            perm = rng.permutation(n); ic, it = perm[:ncal], perm[ncal:]
            s_c, s_t = B["sp"][ic], B["sp"][it]
            for a in alphas:
                for meth, uc, ut in [("CP-abs", np.ones(ncal), np.ones(len(it))),
                                     ("CP-norm (GBM)", B["up"][ic], B["up"][it]),
                                     ("CP-norm (ens. spread)", B["ue"][ic], B["ue"][it])]:
                    q = cp_quantile(s_c / uc, a); b = q * ut
                    res.setdefault((meth, a), []).append((np.mean(s_t <= b), np.median(b)))
                for meth, z in [("Ensemble ±z (pointwise)", ndtri(1 - a / 2)), ("Ensemble ±z (Bonferroni)", ndtri(1 - a / (2 * G.sum())))]:
                    sd = np.nanstd(B["ivm"][:, it], 0)
                    cov = np.all(np.where(G, np.abs(B["ivp"][it] - B["ref_p"][it]) <= z * sd, True).reshape(len(it), -1), 1)
                    wid = np.median(np.where(G, z * sd / W_SPREAD, 0).reshape(len(it), -1).max(1))
                    res.setdefault((meth, a), []).append((cov.mean(), wid))
        for (meth, a), v in res.items():
            v = np.array(v)
            rows.append([MODEL_LABEL[model], meth, a, f"{1-a:.2f}", f"{v[:,0].mean():.3f} ± {v[:,0].std():.3f}", f"{np.median(v[:,1]):.3g}"])
        RES.setdefault("E2", {})[model] = {f"{m}|{a}": [float(np.mean(np.array(v)[:, 0])), float(np.median(np.array(v)[:, 1]))] for (m, a), v in res.items()}
        key = {"heston": 3, "bates": 5, "rbergomi": 5}[model]
        perm = rng.permutation(n); ic, it = perm[:ncal], perm[ncal:]
        qa = cp_quantile(B["sp"][ic], 0.1); qn = cp_quantile(B["sp"][ic] / B["up"][ic], 0.1)
        kv = B["theta_p"][it, key]; edges = np.quantile(kv, np.linspace(0, 1, 6))
        for bi in range(5):
            m_ = (kv >= edges[bi]) & (kv <= edges[bi + 1])
            cond_rows.append([MODEL_LABEL[model], MODELS[model]["names"][key], f"[{edges[bi]:.3g},{edges[bi+1]:.3g}]",
                              f"{np.mean(B['sp'][it][m_] <= qa):.3f}", f"{np.mean(B['sp'][it][m_] <= qn*B['up'][it][m_]):.3f}"])
        CERT[model] = Certified(model, ens, B["errm"], G, B["sp"][ic], B["up"][ic], B["xp"][ic], alpha=0.1, pw_q68=B["pw"])
        CERT[model].V, CERT[model].lam, CERT[model].resid_diag = B["V"], B["lam"], B["resid_diag"]
        CERT[model]._B = B; CERT[model]._split = (ic, it)
        for sc in ["concentrated", "hard"]:
            sp = D["shift_" + sc]; ok = valid_rows(sp, G); th = sp["theta"][ok]
            xs = to_x(th, model); _, ivs = ens.prices_and_iv(xs); ss = sup_scores(ivs, sp["iv"][ok], G); us = B["errm"](xs)
            for a in [0.05, 0.1]:
                ra = []
                for r in range(min(cfg["cp_repeats"], 100)):
                    perm = rng.permutation(n); ic2 = perm[:ncal]
                    s_c, u_c, x_c = B["sp"][ic2], B["up"][ic2], B["xp"][ic2]
                    qa_ = cp_quantile(s_c, a); qn_ = cp_quantile(s_c / u_c, a)
                    lw_c = shift_logdensity(model, sc, to_theta(x_c, model)); lw_t = shift_logdensity(model, sc, th)
                    qw = weighted_cp_threshold(s_c / u_c, lw_c, lw_t, a)
                    ra.append([np.mean(ss <= qa_), np.mean(ss <= qn_ * us), np.mean(ss <= qw * us),
                               qa_, np.median(qn_ * us), np.median(qw * us)])
                    RES.setdefault("E2_defer", {})[f"{model}|{sc}|{a}"] = float(np.mean(~np.isfinite(qw)))
                ra = np.array(ra)
                for k_, meth in enumerate(["CP-abs", "CP-norm (GBM)", "Weighted CP-norm (ours)"]):
                    wmed = np.median(ra[:, 3 + k_])
                    shift_rows.append([MODEL_LABEL[model], sc, meth, f"{1-a:.2f}", f"{ra[:,k_].mean():.3f} ± {ra[:,k_].std():.3f}",
                                       f"{wmed:.3g}" if np.isfinite(wmed) else "defer (no calibration data nearby)"])
                    RES.setdefault("E2_shift", {}).setdefault(model, {})[f"{sc}|{meth}|{a}"] = [float(ra[:, k_].mean()), float(np.median(ra[:, 3 + k_]))]
        if model == "rbergomi":
            pool = D["pool"]; okp = valid_rows(pool, G)
            vg = bs_vega(KK, TT, pool["iv"][okp])
            noise = np.where(G, 2 * pool["se"][okp] / vg / W_SPREAD, 0).reshape(okp.sum(), -1).max(1)
            RES["E2_rb_noise_share"] = float(np.median(noise) / np.median(B["sp"]))
            LOG(f"[E2] rBergomi: median label-noise contribution / median score = {RES['E2_rb_noise_share']:.2f}")
    df = pd.DataFrame(rows, columns=["Model", "Method", "alpha", "Nominal", "Empirical coverage (mean ± sd)", "Median width (spreads)"])
    df = df.sort_values(["Model", "alpha", "Method"])
    save_table(df, "T3_coverage_prior", "Simultaneous coverage of certificates on the prior test distribution.")
    save_table(pd.DataFrame(shift_rows, columns=["Model", "Shift", "Method", "Nominal", "Empirical coverage", "Median width (spreads)"]),
               "T3b_coverage_shift", "Coverage under calibration-induced covariate shift.")
    save_table(pd.DataFrame(cond_rows, columns=["Model", "Parameter", "Bin", "Coverage CP-abs", "Coverage CP-norm"]),
               "T3c_conditional_coverage", "Binned conditional coverage at nominal 0.90.")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1), sharey=True)
    meths = ["CP-abs", "CP-norm (GBM)", "CP-norm (ens. spread)", "Ensemble ±z (pointwise)", "Ensemble ±z (Bonferroni)"]
    for j, model in enumerate(MODELS):
        R = RES["E2"][model]
        for k, meth in enumerate(meths):
            aa = sorted(alphas)
            ax[j].plot([1 - a for a in aa], [R[f"{meth}|{a}"][0] for a in aa], "o-", color=OKABE[k], label=meth, ms=3.5)
        ax[j].plot([0.75, 1], [0.75, 1], "k--", lw=0.8); ax[j].set_title(MODEL_LABEL[model])
        ax[j].set_xlabel("nominal coverage 1-α"); ax[j].set_xlim(0.78, 1.0)
    ax[0].set_ylabel("empirical simultaneous coverage"); ax[0].legend(frameon=False, fontsize=6.5)
    fig.suptitle("RQ2: conformal certificates are valid; deep-ensemble bands are not")
    save_fig(fig, "fig04_coverage_prior")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
    for j, model in enumerate(MODELS):
        R = RES["E2_shift"][model]; xs = np.arange(2)
        for k, meth in enumerate(["CP-abs", "CP-norm (GBM)", "Weighted CP-norm (ours)"]):
            ax[j].bar(xs + (k - 1) * 0.26, [R[f"{sc}|{meth}|0.1"][0] for sc in ["concentrated", "hard"]], 0.26, color=OKABE[k], label=meth)
        ax[j].axhline(0.9, color="k", ls="--", lw=0.8); ax[j].set_xticks(xs); ax[j].set_xticklabels(["concentrated", "hard region"])
        ax[j].set_title(MODEL_LABEL[model]); ax[j].set_ylim(0.5, 1.0)
    ax[0].set_ylabel("coverage at nominal 0.90"); ax[0].legend(frameon=False)
    fig.suptitle("RQ2: coverage under calibration-induced covariate shift")
    save_fig(fig, "fig05_coverage_shift")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    pairs = {"heston": (3, 1), "bates": (5, 6), "rbergomi": (5, 3)}
    for j, model in enumerate(MODELS):
        B = CERT[model]._B; i1, i2 = pairs[model]
        bw = CERT[model].q * B["up"]
        sc_ = ax[j].scatter(B["theta_p"][:, i1], B["theta_p"][:, i2], c=bw, s=4, cmap="magma", vmax=np.quantile(bw, 0.98))
        ax[j].set_xlabel(MODELS[model]["tex"][i1]); ax[j].set_ylabel(MODELS[model]["tex"][i2]); ax[j].set_title(MODEL_LABEL[model])
        plt.colorbar(sc_, ax=ax[j], label="90% certificate (spreads)")
    fig.suptitle("Locally adaptive certificate width across parameter space")
    save_fig(fig, "fig06_certificate_map")
    return CERT


def E3_gate(data, CERT, cfg):
    LOG("== E3/RQ3 certified gate: safety and efficiency")
    kappas = [0.5, 1.0, 2.0, 4.0, 8.0]; rows = []; curves = {}
    for model in MODELS:
        Cc = CERT[model]; B = Cc._B; ic, it = Cc._split
        D = data[model]; G = D["G"]
        tsets = {"prior": (B["theta_p"][it], B["sp"][it], None)}
        sp = D["shift_hard"]; ok = valid_rows(sp, G); th = sp["theta"][ok]
        _, ivs = Cc.predict(th); tsets["hard"] = (th, sup_scores(ivs, sp["iv"][ok], G), "hard")
        t_ex = D["t_exact_single"]
        x1 = to_x(B["theta_p"][:1], model); t0 = time.time()
        for _ in range(20): Cc.ens.prices_and_iv(x1); Cc.errm(x1)
        t_sur = (time.time() - t0) / 20
        RES.setdefault("timing", {})[model] = dict(t_exact=t_ex, t_sur=t_sur)
        for name, (th, s, sh) in tsets.items():
            b = Cc.cert(th, shift=sh)
            for k in kappas:
                ps = b <= k
                fe = 1 - ps.mean(); ug = np.mean(ps & (s > k)); uu = np.mean(s > k)
                speed = t_ex / (t_sur + fe * t_ex)
                rows.append([MODEL_LABEL[model], name, k, f"{100*fe:.1f}", f"{100*ug:.2f}", f"{100*uu:.1f}", f"{speed:.1f}x"])
                curves.setdefault((model, name), []).append((k, fe, ug, uu, speed))
    df = pd.DataFrame(rows, columns=["Model", "Test distribution", "kappa (spreads)", "% exact calls", "% unsafe (gated)",
                                     "% unsafe (ungated surrogate)", "speed-up vs exact"])
    save_table(df, "T4_gate", "Certified gate at alpha = 0.10: exact-pricer usage and unsafe-output rates.")
    RES["E3"] = {f"{k[0]}|{k[1]}": v for k, v in curves.items()}
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    for j, model in enumerate(MODELS):
        for name, ls in [("prior", "-"), ("hard", "--")]:
            c = np.array(curves[(model, name)])
            ax[j].plot(c[:, 0], 100 * c[:, 3], ls, color=OKABE[3], marker="o", ms=3, label=f"ungated surrogate ({name})")
            ax[j].plot(c[:, 0], 100 * c[:, 2], ls, color=OKABE[2], marker="s", ms=3, label=f"certified gate ({name})")
            ax[j].plot(c[:, 0], 100 * c[:, 1], ls, color=OKABE[0], marker="^", ms=3, label=f"% exact calls ({name})")
        ax[j].axhline(10, color="k", lw=0.7, ls=":"); ax[j].set_xscale("log"); ax[j].set_xlabel("tolerance κ (half-spreads)")
        ax[j].set_xticks(kappas); ax[j].set_xticklabels([f"{k:g}" for k in kappas]); ax[j].minorticks_off()
        ax[j].set_title(MODEL_LABEL[model])
    ax[0].set_ylabel("% of evaluations"); ax[0].legend(frameon=False, fontsize=6)
    fig.suptitle("RQ3: the gate keeps unsafe outputs below α = 10% (dotted) at any tolerance (κ=2: full bid-ask spread)")
    save_fig(fig, "fig07_gate")


KAPPA = 2.0


def refine_exact_surjac(fex, fsu, y, G, x0, max_nfev=12):
    cnt = [0]

    def res(x):
        cnt[0] += 1
        r = ((fex(x) - y) / W_SPREAD)[G]; return np.where(np.isfinite(r), r, 50.0)

    def jac(x):
        h = 1e-3; f0 = ((fsu(x) - y) / W_SPREAD)[G]; J = np.zeros((len(f0), len(x)))
        for k in range(len(x)):
            xk = x.copy(); xk[k] += h if x[k] + h <= 1 else -h
            J[:, k] = (((fsu(xk) - y) / W_SPREAD)[G] - f0) / (xk[k] - x[k])
        return np.nan_to_num(J)
    sol = least_squares(res, x0, jac=jac, bounds=(-np.ones_like(x0), np.ones_like(x0)), method="trf", max_nfev=max_nfev)
    return sol.x, cnt[0]


def E4_point_calibration(data, CERT, cfg, workers):
    LOG("== E4/RQ3 point calibration: exact vs surrogate vs certified")
    rows, raw = [], []
    for model in MODELS:
        Cc = CERT[model]; B = Cc._B; ic, it = Cc._split; G = Cc.G; d = len(MODELS[model]["names"])
        rng = np.random.default_rng(21)
        tg = it[:cfg["n_point_targets"]]
        starts = np.concatenate([np.zeros((1, d)), rng.uniform(-0.8, 0.8, (7, d))])
        for ti in tg:
            th_true = B["theta_p"][ti]; y = B["ref_p"][ti] + 0.5 * W_SPREAD * rng.standard_normal((NT, NK))
            fex = lambda x: exact_iv(model, to_theta(x, model)[None], cfg)[0]
            fsu = lambda x: Cc.predict(to_theta(x, model)[None])[1][0]
            t0 = time.time(); xe, ne, _ = ls_calibrate(fex, y, G, np.zeros(d), max_nfev=40 * d, diff_step=1e-3); te = time.time() - t0
            t0 = time.time(); best = None
            for s0 in starts:
                xs, ns, f = ls_calibrate(fsu, y, G, s0, max_nfev=200)
                if best is None or f < best[2]: best = (xs, ns, f)
            xs = best[0]; ts = time.time() - t0
            t0 = time.time(); b = Cc.cert(to_theta(xs, model)[None])[0]; nce = 0; xc = xs
            if b > KAPPA:
                xc, nce = refine_exact_surjac(fex, fsu, y, G, xs, max_nfev=12)
            tc = ts + time.time() - t0
            xt = to_x(th_true, model)
            for meth, xx, tt_, ncalls in [("exact pricer", xe, te, ne), ("surrogate only", xs, ts, 0), ("certified (κ=2)", xc, tc, nce)]:
                fit = np.sqrt(np.nanmean((((fex(xx) - y) / W_SPREAD)[G]) ** 2))
                raw.append([model, meth, tt_, ncalls, float(np.sqrt(np.mean((xx - xt) ** 2))), fit])
    R = pd.DataFrame(raw, columns=["model", "method", "secs", "exact_calls", "param_err", "fit"])
    for model in MODELS:
        te = R[(R.model == model) & (R.method == "exact pricer")].secs.median()
        for meth in ["exact pricer", "surrogate only", "certified (κ=2)"]:
            r = R[(R.model == model) & (R.method == meth)]
            rows.append([MODEL_LABEL[model], meth, f"{r.secs.median():.3g}", f"{te / r.secs.median():.1f}x", f"{r.exact_calls.mean():.1f}",
                         f"{r.param_err.median():.3f}", f"{r.fit.median():.3f}", f"{100*np.mean(r.fit <= 1.0):.0f}%"])
    df = pd.DataFrame(rows, columns=["Model", "Method", "median time (s)", "speed-up", "mean exact calls",
                                     "median param. error (normalised)", "median fit RMSE (spreads, exact pricer)", "% fits within 1 spread"])
    save_table(df, "T5_point_calibration", "Point calibration to noisy synthetic quotes (noise = 0.5 half-spread).")
    RES["E4"] = R.groupby(["model", "method"]).median(numeric_only=True).reset_index().to_dict("records")
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.0))
    for k, meth in enumerate(["exact pricer", "surrogate only", "certified (κ=2)"]):
        ax[0].bar(np.arange(3) + (k - 1) * 0.26, [R[(R.model == m) & (R.method == meth)].secs.median() for m in MODELS], 0.26, color=OKABE[k], label=meth)
        ax[1].bar(np.arange(3) + (k - 1) * 0.26, [R[(R.model == m) & (R.method == meth)].fit.median() for m in MODELS], 0.26, color=OKABE[k])
    for a in ax: a.set_xticks(range(3)); a.set_xticklabels([MODEL_LABEL[m] for m in MODELS])
    ax[0].set_yscale("log"); ax[0].set_ylabel("median wall-clock (s)"); ax[1].set_ylabel("fit RMSE (spreads, exact pricer)")
    ax[1].axhline(np.sqrt(0.25), color="k", ls=":", lw=0.8)
    ax[0].legend(frameon=False); fig.suptitle("RQ3: certified calibration keeps exact-pricer quality at surrogate cost")
    save_fig(fig, "fig08_point_calibration")


def init_ls(Cc, y, G, model):
    d = len(MODELS[model]["names"]); out = []
    for i in range(len(y)):
        fsu = lambda x: Cc.predict(to_theta(x, model)[None])[1][0]
        best = None
        for s0 in [np.zeros(d), np.full(d, 0.4), np.full(d, -0.4)]:
            xs, _, f = ls_calibrate(fsu, y[i], G, s0, max_nfev=150)
            if best is None or f < best[1]: best = (xs, f)
        out.append(best[0])
    th = to_theta(np.clip(np.array(out), -0.97, 0.97), model)
    return theta_to_z(th, model)


def init_ls_exact(model, y, G, cfg):
    d = len(MODELS[model]["names"]); out = []
    for i in range(len(y)):
        fex = lambda x: exact_iv(model, to_theta(x, model)[None], cfg)[0]
        best = None
        for s0 in [np.zeros(d), np.full(d, 0.4), np.full(d, -0.4)]:
            xs, _, f = ls_calibrate(fex, y[i], G, s0, max_nfev=60 * d, diff_step=1e-4)
            if best is None or f < best[1]: best = (xs, f)
        out.append(best[0])
    return theta_to_z(to_theta(np.clip(np.array(out), -0.995, 0.995), model), model)


E5_MODELS = ["heston", "rbergomi"]


def E5_bayesian(data, CERT, cfg):
    LOG("== E5/RQ4 Bayesian calibration: posterior validity and delayed acceptance")
    rows = []; keep_show = {}; ranks_store = {}
    for model in E5_MODELS:
        Cc = CERT[model]; B = Cc._B; ic, it = Cc._split; G = Cc.G; p = len(MODELS[model]["names"])
        Dn = min(cfg["mcmc_D"], len(it)); idx = it[:Dn]
        th_true = B["theta_p"][idx]; ref = B["ref_p"][idx]
        for nu in cfg["noise_levels"]:
            rng = np.random.default_rng(int(1000 * nu) + 5)
            sd = np.broadcast_to(nu * W_SPREAD, ref.shape).copy()
            y = ref + sd * rng.standard_normal(ref.shape)
            if model == "rbergomi":
                pool = data[model]["pool"]; okp = valid_rows(pool, G)
                se_iv = pool["se"][okp][idx] / np.maximum(bs_vega(KK, TT, ref), 1e-6)
                sd = np.sqrt(sd ** 2 + np.nan_to_num(se_iv, nan=0.0) ** 2)
            z_sur = init_ls(Cc, y, G, model)
            kinds = ["naive", "aware"] + (["exact", "DA"] if MODELS[model]["exact"] else [])
            z_ex = init_ls_exact(model, y, G, cfg) if MODELS[model]["exact"] else None
            post = {}; meta = {}
            for kind in kinds:
                t0 = time.time()
                if kind == "DA":
                    lp0 = LogPost(model, y, sd, G, "exact", Cc, cfg)
                    C0 = laplace_cov(lp0, z_ex); lp0.calls = 0
                    S, acc = mcmc_da_local(lp0, z_ex, 2 * cfg["mcmc_burn"], 2 * cfg["mcmc_keep"], 2 * cfg["mcmc_thin"], np.random.default_rng(7), C0)
                    calls = lp0.calls
                else:
                    lp = LogPost(model, y, sd, G, kind, Cc, cfg)
                    zz = z_ex if kind == "exact" else z_sur
                    C0 = laplace_cov(lp, zz); lp.calls = 0
                    S, acc, _ = mcmc(lp, zz, cfg["mcmc_burn"], cfg["mcmc_keep"], cfg["mcmc_thin"], np.random.default_rng(7), C0=C0)
                    calls = lp.calls
                post[kind] = z_to_theta(S, model)
                meta[kind] = (calls, acc, time.time() - t0)
            for kind in kinds:
                TH = post[kind]; calls, acc, secs = meta[kind]
                L = TH.shape[1]
                lo_, hi_ = np.quantile(TH, 0.05, 1), np.quantile(TH, 0.95, 1)
                cov = np.mean((th_true >= lo_) & (th_true <= hi_))
                rk = sbc_ranks(TH, th_true); ranks_store[(model, nu, kind)] = (rk, L)
                pmin = min(chi2_uniform_p(rk[:, j], L) for j in range(p))
                width = np.mean(np.quantile(to_u(TH, model), 0.95, 1) - np.quantile(to_u(TH, model), 0.05, 1))
                zerr = np.mean(np.abs(TH.mean(1) - th_true) / (TH.std(1) + 1e-12))
                ks = np.nan
                if "exact" in post and kind != "exact":
                    ks = np.mean([stats.ks_2samp(TH[d_, :, j], post["exact"][d_, :, j]).statistic for d_ in range(Dn) for j in range(p)])
                cps = calls / (Dn * (cfg["mcmc_burn"] + cfg["mcmc_keep"]))
                ess = ess_mean(theta_to_z(TH, model))
                epc = ess / max(calls / Dn, 1e-12) * 1000 if calls > 0 else np.nan
                rows.append([MODEL_LABEL[model], nu, kind, f"{cov:.3f}", f"{pmin:.3g}", f"{width:.3f}", f"{zerr:.2f}",
                             "" if np.isnan(ks) else f"{ks:.3f}", f"{cps:.2f}", "" if np.isnan(epc) else f"{epc:.2f}",
                             f"{np.mean(acc):.2f}", f"{secs:.0f}"])
                RES.setdefault("E5", {})[f"{model}|{nu}|{kind}"] = dict(cov90=float(cov), sbc_pmin=float(pmin), width=float(width),
                                                                        zerr=float(zerr), ks_vs_exact=None if np.isnan(ks) else float(ks),
                                                                        exact_calls_per_step=float(cps), ess=float(ess),
                                                                        ess_per_1000_calls=None if np.isnan(epc) else float(epc))
                LOG(f"[E5] {model} nu={nu} {kind}: cov90={cov:.3f} sbc_pmin={pmin:.3g} width={width:.3f} ks={ks} calls/step={cps:.3f} ({secs:.0f}s)")
            if nu == min(cfg["noise_levels"]):
                keep_show[model] = (post, th_true)
    df = pd.DataFrame(rows, columns=["Model", "noise (x half-spread)", "posterior", "coverage of 90% CI", "SBC min p-value",
                                     "mean 90% CI width (prior-normalised)", "mean |bias|/post.sd", "KS vs exact posterior",
                                     "reference calls (rel. to exact chain)", "ESS per 1000 reference calls", "acceptance", "secs"])
    save_table(df, "T6_bayesian", "Posterior validity across noise levels (naive plug-in vs certificate-aware vs exact and delayed acceptance).")
    fig, ax = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True)
    for j, model in enumerate(E5_MODELS):
        for k, (kind, lab) in enumerate([("naive", "plug-in surrogate"), ("aware", "certificate-aware (ours)"),
                                         ("exact", "exact pricer"), ("DA", "delayed acceptance (ours)")]):
            ys = [RES["E5"].get(f"{model}|{nu}|{kind}", {}).get("cov90", np.nan) for nu in cfg["noise_levels"]]
            if not np.all(np.isnan(ys)):
                ax[j].plot(cfg["noise_levels"], ys, marker="o", color=OKABE[[3, 2, 7, 0][k]], label=lab, ms=3.5, ls=["-", "-", ":", "--"][k])
        ax[j].axhline(0.9, color="k", lw=0.8, ls="--"); ax[j].set_xscale("log")
        cw = RES.get("E2", {}).get(model, {}).get("CP-norm (GBM)|0.1", [np.nan, np.nan])[1]
        ax[j].set_title(f"{MODEL_LABEL[model]} (median 90% certificate = {cw:.2f} half-spreads)")
        ax[j].set_xlabel("quote noise (half-spreads)")
    ax[0].set_ylabel("coverage of 90% credible intervals"); ax[0].legend(frameon=False, fontsize=6.5); ax[0].set_ylim(0.4, 1.02)
    fig.suptitle("RQ4: plug-in inference is safe only when the certificate is small relative to the quote noise")
    save_fig(fig, "fig09_posterior_coverage")
    nu0 = min(cfg["noise_levels"])
    fig, ax = plt.subplots(2, 2, figsize=(7.5, 4.6))
    for j, model in enumerate(E5_MODELS):
        for i, kind in enumerate(["naive", "aware"]):
            rk, L = ranks_store[(model, nu0, kind)]
            ax[i, j].hist(rk.ravel(), bins=10, range=(0, L + 1), color=OKABE[[3, 2][i]], alpha=0.85)
            ax[i, j].axhline(rk.size / 10, color="k", ls="--", lw=0.8)
            ax[i, j].set_title(f"{MODEL_LABEL[model]} – {'plug-in' if kind=='naive' else 'certificate-aware'}")
    ax[1, 0].set_xlabel("rank of true parameter among posterior draws")
    fig.suptitle(f"Simulation-based calibration, quote noise = {nu0} half-spread (uniform = valid)")
    save_fig(fig, "fig10_sbc")
    fig, ax = plt.subplots(2, 6, figsize=(13, 4.2))
    for r, model in enumerate(E5_MODELS):
        post, th_true = keep_show[model]; p = len(MODELS[model]["names"])
        for j in range(6):
            if j >= p:
                ax[r, j].axis("off"); continue
            for kind, col, ls in [("exact", OKABE[7], "-"), ("DA", OKABE[0], "--"), ("naive", OKABE[3], "-"), ("aware", OKABE[2], "-")]:
                if kind in post:
                    ax[r, j].hist(post[kind][0, :, j], bins=25, density=True, histtype="step", color=col, ls=ls, lw=1.2, label=kind)
            ax[r, j].axvline(th_true[0, j], color="k", lw=0.8); ax[r, j].set_xlabel(MODELS[model]["tex"][j])
        ax[r, 0].set_ylabel(MODEL_LABEL[model])
    ax[0, 0].legend(frameon=False, fontsize=6.5)
    fig.suptitle("Posterior marginals for one dataset (lowest noise); vertical line = truth")
    save_fig(fig, "fig11_posterior_marginals")


def calibrate_posterior(model, y, sd, G, kind, Cc, cfg, nch, seed=0, nstart=12):
    p = len(MODELS[model]["names"])
    lp = LogPost(model, np.repeat(y[None], nch, 0), np.repeat(sd[None], nch, 0), G, kind, Cc, cfg)
    lp1 = LogPost(model, y[None], sd[None], G, kind, Cc, cfg)
    modes, best = find_modes(lp1, nstart=nstart, seed=seed)
    m = modes[0]
    z0 = np.array([m[i % len(m)][1] for i in range(nch)])
    mix = mixture_from_modes(lp, [m] * nch)
    C0 = laplace_cov(lp, z0)
    z0 = z0 + 0.3 * np.einsum("dij,dj->di", np.linalg.cholesky(C0), np.random.default_rng(seed).standard_normal((nch, p)))
    S, acc, _ = mcmc(lp, z0, 2 * cfg["mcmc_burn"], cfg["mcmc_keep"], cfg["mcmc_thin"], np.random.default_rng(seed + 1), C0=C0, mix=mix)
    return S, acc


def E6_misspecification(data, CERT, cfg, workers):
    LOG("== E6/RQ5-6 rough market: model fit, Hurst exponent and exotic model risk")
    th_mkt = np.array([0.03, 0.045, 1.5, 1.9, -0.9, 0.07])
    c_mkt = rbergomi_prices(th_mkt[None], cfg["misspec_paths"], cfg["rb_spy"], seed=99)[0]
    iv_true = prices_to_iv(c_mkt)
    rng = np.random.default_rng(3)
    nu = 0.5; sd = nu * W_SPREAD
    y = iv_true + sd * rng.standard_normal(iv_true.shape)
    rows = []; post = {}; fits = {}
    for model in MODELS:
        Cc = CERT[model]; G = Cc.G & np.isfinite(y)
        p = len(MODELS[model]["names"])
        nch = cfg["showcase_chains"]
        kind = "exact" if MODELS[model]["exact"] else "aware"
        S, acc = calibrate_posterior(model, y, sd, G, kind, Cc, cfg, nch, seed=8)
        TH = z_to_theta(S, model)
        rh = gelman_rhat(theta_to_z(TH, model))
        flat = TH.reshape(-1, p); post[model] = flat
        draws = flat[np.random.default_rng(0).choice(len(flat), min(40, len(flat)), replace=False)]
        ivs = np.stack([exact_iv(model, th[None], cfg, seed=555)[0] for th in draws])
        ivm = np.nanmean(ivs, 0); fits[model] = ivs
        r_all = np.sqrt(np.nanmean((((ivm - y) / W_SPREAD)[G]) ** 2))
        Gs = G.copy(); Gs[2:] = False
        r_short = np.sqrt(np.nanmean((((ivm - y) / W_SPREAD)[Gs]) ** 2))
        rows.append([MODEL_LABEL[model], "exact" if kind == "exact" else "certificate-aware", f"{r_all:.2f}", f"{r_short:.2f}", f"{rh.max():.3f}", f"{np.mean(acc):.2f}"])
        RES.setdefault("E6", {})[model] = dict(fit_all=float(r_all), fit_short=float(r_short), rhat_max=float(rh.max()), posterior=kind)
    hpost = post["rbergomi"][:, 5]
    RES["E6"]["H_post"] = [float(np.mean(hpost)), float(np.quantile(hpost, 0.05)), float(np.quantile(hpost, 0.95))]
    save_table(pd.DataFrame(rows, columns=["Model", "posterior", "fit RMSE all (spreads, reference pricer)", "fit RMSE T<=0.1 (spreads)", "max R-hat", "acceptance"]),
               "T7_misspecification_fit", "Certificate-aware Bayesian calibration to a rough (rBergomi, H=0.07) market surface.")
    exo = {}; jobs = []
    for model in MODELS:
        sel = post[model][np.random.default_rng(2).choice(len(post[model]), cfg["exotic_post"], replace=False)]
        jobs += [(model, th, cfg["exotic_paths"], 1234) for th in sel]
    with ProcessPoolExecutor(max(1, workers)) as ex:
        vals = list(ex.map(_exo_job, jobs))
    k = 0
    for model in MODELS:
        exo[model] = np.array(vals[k:k + cfg["exotic_post"]]); k += cfg["exotic_post"]
    truth = exotics_rbergomi(th_mkt, 20 * cfg["exotic_paths"], 4321)
    mcse = np.std([exotics_rbergomi(th_mkt, cfg["exotic_paths"], 50 + i) for i in range(4)], 0, ddof=1)
    RES["E6_exotic_mc_se_bp"] = (1e4 * mcse).tolist()
    erows = []
    for j, nm in enumerate(["down-and-out put (B=0.8)", "forward-start call", "vanilla ATM call (T=1)"]):
        for model in MODELS:
            v = exo[model][:, j]
            q5, q95 = np.quantile(v, [0.05, 0.95])
            erows.append([nm, MODEL_LABEL[model], f"{1e4*v.mean():.1f}", f"[{1e4*q5:.1f}, {1e4*q95:.1f}]", f"{1e4*truth[j]:.1f}",
                          f"{100*(v.mean()-truth[j])/truth[j]:+.1f}%", "yes" if q5 <= truth[j] <= q95 else "no"])
            RES.setdefault("E6_exotics", {})[f"{nm}|{model}"] = dict(mean=float(v.mean()), q5=float(q5), q95=float(q95), truth=float(truth[j]))
    save_table(pd.DataFrame(erows, columns=["Product", "Calibrated model", "posterior mean (bp of fwd)", "90% interval (bp)",
                                            "true rough price (bp)", "bias", "truth inside interval"]),
               "T8_exotic_model_risk", "Model risk: exotic prices under posteriors calibrated to the same vanilla surface. "
               f"Intervals reflect posterior uncertainty; Monte Carlo s.e. per price ~ {', '.join(f'{v:.1f}' for v in 1e4*mcse)} bp.")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    for jj, (j, col) in enumerate([(0, OKABE[0]), (1, OKABE[1])]):
        ax[jj].errorbar(LOGK, y[j], yerr=sd[j], fmt="o", color="k", ms=3, label="rough market quotes")
        for k_, model in enumerate(MODELS):
            q5, q50, q95 = np.nanquantile(fits[model][:, j], [0.05, 0.5, 0.95], 0)
            ax[jj].plot(LOGK, q50, color=OKABE[k_ + 2], label=MODEL_LABEL[model]); ax[jj].fill_between(LOGK, q5, q95, color=OKABE[k_ + 2], alpha=0.25)
        ax[jj].set_title(f"T = {TGRID[j]}"); ax[jj].set_xlabel("log-moneyness k"); ax[jj].set_ylabel("implied vol")
    ax[0].legend(frameon=False, fontsize=6.5)
    i0, i1 = 4, 5
    sk_true = (y[:, i1] - y[:, i0]) / (LOGK[i1] - LOGK[i0])
    ax[2].plot(TGRID, -sk_true, "ko", ms=3, label="market")
    for k_, model in enumerate(MODELS):
        sk = -(fits[model][:, :, i1] - fits[model][:, :, i0]) / (LOGK[i1] - LOGK[i0])
        ax[2].plot(TGRID, np.nanmedian(sk, 0), color=OKABE[k_ + 2], label=MODEL_LABEL[model])
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("T"); ax[2].set_ylabel("-ATM skew"); ax[2].set_title("ATM skew term structure")
    fig.suptitle("RQ5: rough market, posterior predictive surfaces (reference pricer, median and 90% bands) and ATM skew")
    save_fig(fig, "fig12_misspecification_fit")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.0))
    ax[0].hist(hpost, bins=30, color=OKABE[2], density=True); ax[0].axvline(0.07, color="k", ls="--", label="true H")
    ax[0].set_xlabel("H"); ax[0].set_title("posterior of the Hurst exponent"); ax[0].legend(frameon=False)
    for k_, model in enumerate(MODELS):
        v = exo[model][:, 1] * 1e4
        ax[1].scatter(exo[model][:, 2] * 1e4, v, s=8, color=OKABE[k_ + 2], label=MODEL_LABEL[model])
    ax[1].scatter([truth[2] * 1e4], [truth[1] * 1e4], marker="*", s=120, color="k", label="truth")
    ax[1].set_xlabel("vanilla ATM call (bp)"); ax[1].set_ylabel("forward-start call (bp)"); ax[1].legend(frameon=False, fontsize=6.5)
    ax[1].set_title("same vanillas, different exotics")
    save_fig(fig, "fig13_hurst_exotics")


def E7_cost(data, info, cfg):
    LOG("== E7 cost accounting")
    rows = []
    for model in MODELS:
        D = data[model]
        gen = sum(D[k]["secs"] for k in ["train", "val", "err", "pool"])
        tr = sum(v["train_secs"] for (a, s), v in info[model].items() if a == "cons")
        if model not in RES.get("timing", {}):
            th1 = data[model]["pool"]["theta"][:3]; t0 = time.time()
            for t_ in th1: exact_iv(model, t_[None], cfg)
            RES.setdefault("timing", {})[model] = dict(t_exact=(time.time() - t0) / 3, t_sur=np.nan)
        tm = RES["timing"][model]
        e4 = [r for r in RES["E4"] if r["model"] == model]
        te = [r["secs"] for r in e4 if r["method"] == "exact pricer"][0]
        tc = [r["secs"] for r in e4 if r["method"] == "certified (κ=2)"][0]
        be = (gen + tr) / max(te - tc, 1e-9) if te > tc else np.inf
        rows.append([MODEL_LABEL[model], f"{gen:.0f}", f"{tr:.0f}", f"{1e3*tm['t_exact']:.2f}", f"{1e3*tm['t_sur']:.2f}",
                     f"{tm['t_exact']/tm['t_sur']:.0f}x", f"{te:.2f}", f"{tc:.2f}", f"{be:.0f}" if np.isfinite(be) else "n/a"])
    df = pd.DataFrame(rows, columns=["Model", "offline data (s, wall)", "offline training (s)", "exact eval (ms)",
                                     "certified surrogate eval (ms)", "per-eval speed-up", "exact calibration (s)",
                                     "certified calibration (s)", "break-even # calibrations"])
    save_table(df, "T9_cost", "Cost accounting including offline data generation and training.")
    RES["E7"] = df.to_dict("records")


def _e8_load_surface(path):
    df = pd.read_csv(path)
    y = np.full((NT, NK), np.nan); sd = np.full((NT, NK), np.nan)
    for _, r in df.iterrows():
        j = np.argmin(np.abs(TGRID - r["T"])); i = np.argmin(np.abs(LOGK - r["k"]))
        if abs(TGRID[j] - r["T"]) < 0.02 and abs(LOGK[i] - r["k"]) < 0.02:
            y[j, i] = r["iv"]
            hs = r["half_spread"] if "half_spread" in df.columns and np.isfinite(r["half_spread"]) else W_SPREAD[j, i]
            sd[j, i] = max(hs, 0.001)
    return y, sd


def _e8_fast_fit(model, y, sd, Cc, cfg, warm=None, seed=0, nsobol=4, max_nfev=120):
    G = Cc.G & np.isfinite(y) & np.isfinite(sd)
    if G.sum() < 8:
        return None
    yy = np.nan_to_num(y, nan=0.2); ss = np.where(np.isfinite(sd), sd, 1.0)
    kind = "exact" if MODELS[model]["exact"] else "naive"
    lp = LogPost(model, yy[None], ss[None], G, kind, Cc, cfg)
    p = len(MODELS[model]["names"])
    from scipy.stats import qmc
    starts = list(theta_to_z(from_u(np.clip(qmc.Sobol(p, scramble=True, seed=seed).random(nsobol), 0.03, 0.97), model), model))
    if warm is not None:
        starts = [np.asarray(warm)] + starts
    best, bestv = None, -np.inf
    for s0 in starts:
        try:
            r = least_squares(lambda z: lp.resid(z[None], [0])[0], np.clip(s0, -5, 5), method="trf", max_nfev=max_nfev,
                              bounds=(-6 * np.ones(p), 6 * np.ones(p)))
            v = lp(r.x[None], [0])[0]
            if np.isfinite(v) and v > bestv:
                best, bestv = r.x, v
        except Exception:
            pass
    if best is None:
        return None
    if not MODELS[model]["exact"]:
        def r_ex(z):
            r = ((exact_iv(model, z_to_theta(z[None], model), cfg, seed=555)[0] - yy) / ss)[G]
            return np.where(np.isfinite(r), r, 50.0)
        def j_su(z):
            f0 = lp.resid(z[None], [0])[0]; J = np.zeros((len(f0), p))
            for k_ in range(p):
                zk = z.copy(); zk[k_] += 1e-3; J[:, k_] = (lp.resid(zk[None], [0])[0] - f0) / 1e-3
            return np.nan_to_num(J)
        try:
            rr = least_squares(r_ex, best, jac=j_su, method="trf", max_nfev=12, bounds=(-6 * np.ones(p), 6 * np.ones(p)))
            if np.sum(rr.fun ** 2) < np.sum(r_ex(best) ** 2):
                best = rr.x
        except Exception:
            pass
    th = z_to_theta(best[None], model)
    iv_ref = exact_iv(model, th, cfg, seed=555)[0]
    Gf = G & np.isfinite(iv_ref)
    if Gf.sum() < 0.8 * G.sum():
        return None
    res = (iv_ref - yy)[Gf]
    sig_m = float(np.sqrt(max(np.mean(res ** 2 - ss[Gf] ** 2), 0.0)))
    Gs = Gf.copy(); Gs[2:] = False
    return dict(z=best.tolist(), theta=th[0].tolist(), quotes=int(Gf.sum()),
                rmse_bp=float(1e4 * np.sqrt(np.mean(res ** 2))),
                fit_all=float(np.sqrt(np.mean((res / ss[Gf]) ** 2))),
                fit_short=float(np.sqrt(np.mean((((iv_ref - yy) / ss)[Gs]) ** 2))) if Gs.any() else float("nan"),
                sigma_model_bp=float(1e4 * sig_m))


def _e8_full_posterior(model, y, sd, Cc, cfg, fi, tag):
    G = Cc.G & np.isfinite(y) & np.isfinite(sd)
    yy = np.nan_to_num(y, nan=0.2); ss = np.where(np.isfinite(sd), sd, 1.0)
    kind = "exact" if MODELS[model]["exact"] else "aware"; p = len(MODELS[model]["names"])
    lp1 = LogPost(model, yy[None], ss[None], G, kind, Cc, cfg)
    _, best = find_modes(lp1, nstart=12, seed=fi)
    ivb = exact_iv(model, z_to_theta(best, model), cfg)[0] if kind == "exact" else Cc.predict(z_to_theta(best, model))[1][0]
    res = (ivb - yy)[G]
    sig_m = float(np.sqrt(max(np.mean(res ** 2 - ss[G] ** 2), 0.0)))
    ss_tot = np.sqrt(ss ** 2 + sig_m ** 2)
    S, acc = calibrate_posterior(model, yy, ss_tot, G, kind, Cc, cfg, cfg["showcase_chains"], seed=fi)
    TH = z_to_theta(S, model); rh = float(gelman_rhat(theta_to_z(TH, model)).max()); flat = TH.reshape(-1, p)
    draws = flat[np.random.default_rng(0).choice(len(flat), min(40, len(flat)), replace=False)]
    ivs = np.stack([exact_iv(model, th[None], cfg, seed=555)[0] for th in draws])
    ivm = np.nanmean(ivs, 0)
    Gs = G.copy(); Gs[2:] = False
    return dict(quotes=int(G.sum()), rmse_bp=float(1e4 * np.sqrt(np.nanmean(((ivm - y)[G]) ** 2))),
                fit_all=float(np.sqrt(np.nanmean((((ivm - y) / ss)[G]) ** 2))),
                fit_short=float(np.sqrt(np.nanmean((((ivm - y) / ss)[Gs]) ** 2))) if Gs.any() else float("nan"),
                sigma_model_bp=float(1e4 * sig_m), rhat=rh, mean=flat.mean(0).tolist(),
                q5=np.quantile(flat, 0.05, 0).tolist(), q95=np.quantile(flat, 0.95, 0).tolist(),
                H=flat[:, 5].tolist() if model == "rbergomi" else None, ivs=ivs.tolist())


def _e8_tag_date(tag):
    import re
    m = re.search(r"(\d{4}-\d{2}-\d{2})", tag)
    return pd.Timestamp(m.group(1)) if m else pd.NaT


def E8_market(paths, CERT, cfg, full_every=10, force=False):
    LOG(f"== E8 calibration to real market surfaces: {len(paths)} dates, full posterior on every {full_every}th date")
    cdir = os.path.join(OUT, "e8_cache"); os.makedirs(cdir, exist_ok=True)
    paths = sorted(paths, key=lambda p_: (_e8_tag_date(os.path.basename(p_)), p_))
    E = RES.setdefault("E8", {}); EF = RES.setdefault("E8_daily", {})
    warm = {m: None for m in MODELS}; t0 = time.time()
    for fi, path in enumerate(paths):
        tag = os.path.splitext(os.path.basename(path))[0]
        cf = os.path.join(cdir, f"{tag}_fast.json")
        if os.path.exists(cf) and not force:
            out = json.load(open(cf))
        else:
            y, sd = _e8_load_surface(path); out = {}
            for model in MODELS:
                r = _e8_fast_fit(model, y, sd, CERT[model], cfg, warm=warm[model], seed=fi)
                if r is not None: out[model] = r
            json.dump(out, open(cf, "w"))
        for model, r in out.items():
            warm[model] = r["z"]; EF[f"{tag}|{model}"] = {k: v for k, v in r.items() if k != "z"}
        el = time.time() - t0
        hs = out.get("rbergomi", {}).get("theta", [np.nan] * 6)[5]
        LOG(f"[E8 fast] {fi+1}/{len(paths)} {tag}: " + ", ".join(f"{MODEL_LABEL[m]} {r['rmse_bp']:.1f}bp" for m, r in out.items())
            + f", H={hs:.3f}  (elapsed {el/60:.1f} min)")
    full_idx = sorted(set(range(0, len(paths), max(full_every, 1))) | {len(paths) - 1})
    rows, hrows = [], []
    for n_, fi in enumerate(full_idx):
        path = paths[fi]; tag = os.path.splitext(os.path.basename(path))[0]
        cf = os.path.join(cdir, f"{tag}_full.json")
        y, sd = _e8_load_surface(path)
        if os.path.exists(cf) and not force:
            out = json.load(open(cf))
        else:
            out = {}; ts = time.time()
            for model in MODELS:
                if (CERT[model].G & np.isfinite(y) & np.isfinite(sd)).sum() >= 8:
                    out[model] = _e8_full_posterior(model, y, sd, CERT[model], cfg, fi, tag)
            json.dump(out, open(cf, "w"))
            LOG(f"[E8 full] {n_+1}/{len(full_idx)} {tag} done in {(time.time()-ts)/60:.1f} min")
        for model, r in out.items():
            rows.append([tag, MODEL_LABEL[model], r["quotes"], f"{r['rmse_bp']:.1f}", f"{r['fit_all']:.2f}", f"{r['fit_short']:.2f}",
                         f"{r['sigma_model_bp']:.1f}", f"{r['rhat']:.3f}"] +
                        [f"{nm}={m:.4g} [{a_:.3g},{b_:.3g}]" for nm, m, a_, b_ in zip(MODELS[model]["names"], r["mean"], r["q5"], r["q95"])])
            E[f"{tag}|{model}"] = {k: v for k, v in r.items() if k not in ("ivs", "H")}
        if out.get("rbergomi"):
            h = np.array(out["rbergomi"]["H"])
            hrows.append([tag, f"{h.mean():.3f}", f"[{np.quantile(h,0.05):.3f}, {np.quantile(h,0.95):.3f}]"])
            E[f"{tag}|H"] = [float(h.mean()), float(np.quantile(h, 0.05)), float(np.quantile(h, 0.95))]
        if out:
            js = [j for j in range(NT) if np.isfinite(y[j]).sum() >= 4][:3]
            fig, ax = plt.subplots(1, len(js) + 1, figsize=(3.6 * (len(js) + 1), 3.1))
            for a_i, j in enumerate(js):
                ax[a_i].errorbar(LOGK, y[j], yerr=sd[j], fmt="o", color="k", ms=3, label="SPX quotes (±half-spread)")
                for k_, model in enumerate(out):
                    q5, q50, q95 = np.nanquantile(np.array(out[model]["ivs"])[:, j], [0.05, 0.5, 0.95], 0)
                    ax[a_i].plot(LOGK, q50, color=OKABE[k_ + 2], label=MODEL_LABEL[model])
                    ax[a_i].fill_between(LOGK, q5, q95, color=OKABE[k_ + 2], alpha=0.25)
                ax[a_i].set_title(f"T = {TGRID[j]}"); ax[a_i].set_xlabel("log-moneyness k"); ax[a_i].set_ylabel("implied vol")
            ax[0].legend(frameon=False, fontsize=6.5)
            if out.get("rbergomi"):
                ax[-1].hist(out["rbergomi"]["H"], bins=30, color=OKABE[4], density=True)
                ax[-1].set_xlabel("H"); ax[-1].set_title("posterior of the Hurst exponent")
            fig.suptitle(f"Real SPX surface {tag}: posterior predictive (reference pricer)")
            save_fig(fig, f"fig14_market_{tag}")
    if rows:
        mx = max(len(r) for r in rows); rows = [r + [""] * (mx - len(r)) for r in rows]
        save_table(pd.DataFrame(rows, columns=["date", "Model", "quotes", "fit RMSE (bp)", "fit RMSE (half-spreads)", "fit RMSE T<=0.1 (half-spreads)",
                                               "model-error sd (bp)", "max R-hat"] + [f"param {i+1}" for i in range(mx - 8)]),
                   "T10_market", "Full Bayesian calibration to real SPX surfaces on a subset of dates (posterior mean [90% CI]); "
                                 "fit measured with the reference pricer.")
    if hrows:
        save_table(pd.DataFrame(hrows, columns=["date", "posterior mean H", "90% CI"]), "T11_market_hurst",
                   "Hurst exponent implied by real SPX surfaces (rough Bergomi, certificate-aware posterior).")
    tags = [os.path.splitext(os.path.basename(p_))[0] for p_ in paths]
    daily = []
    for tg in tags:
        for m in MODELS:
            r = EF.get(f"{tg}|{m}")
            if r: daily.append(dict(date=tg, model=m, rmse_bp=r["rmse_bp"], fit_all=r["fit_all"], fit_short=r["fit_short"],
                                    sigma_model_bp=r["sigma_model_bp"], H=r["theta"][5] if m == "rbergomi" else np.nan,
                                    params=" ".join(f"{nm}={v:.4g}" for nm, v in zip(MODELS[m]["names"], r["theta"]))))
    if not daily:
        return
    D = pd.DataFrame(daily)
    save_table(D.assign(model=D.model.map(MODEL_LABEL)).round(4), "T10b_market_daily",
               "Daily point calibration to every real SPX surface (reference-pricer fit).")
    W = D.pivot(index="date", columns="model", values="rmse_bp").dropna()
    from scipy.stats import wilcoxon
    prow = []
    for m in MODELS:
        d_ = D[D.model == m]
        best_share = 100 * (W.idxmin(axis=1) == m).mean() if len(W) else np.nan
        prow.append([MODEL_LABEL[m], len(d_), f"{d_.rmse_bp.median():.1f} [{d_.rmse_bp.quantile(.25):.1f}, {d_.rmse_bp.quantile(.75):.1f}]",
                     f"{d_.fit_short.median():.2f}", f"{d_.sigma_model_bp.median():.1f}", f"{best_share:.0f}%"])
    save_table(pd.DataFrame(prow, columns=["Model", "days", "fit RMSE bp: median [IQR]", "median fit RMSE T<=0.1 (half-spreads)",
                                           "median model-error sd (bp)", "% days lowest error"]),
               "T12_market_panel", "Model comparison across all real trading days (point calibration, reference pricer).")
    trow = []
    for other in [m for m in MODELS if m != "rbergomi"]:
        if "rbergomi" in W and other in W and len(W) >= 6:
            dlt = W["rbergomi"] - W[other]
            try: pv = wilcoxon(dlt).pvalue
            except ValueError: pv = np.nan
            trow.append([f"rough Bergomi vs {MODEL_LABEL[other]}", len(dlt), f"{dlt.median():+.1f}",
                         f"{100*(dlt < 0).mean():.0f}%", f"{pv:.2g}"])
            E[f"paired|rbergomi-{other}"] = dict(n=int(len(dlt)), median_diff_bp=float(dlt.median()), win=float((dlt < 0).mean()), p=float(pv))
    if trow:
        save_table(pd.DataFrame(trow, columns=["comparison", "days", "median diff. fit RMSE (bp)", "% days rough Bergomi better", "Wilcoxon p"]),
                   "T13_market_paired", "Paired comparison of daily fit error on real SPX surfaces (negative = rough Bergomi better).")
    Hs = D[D.model == "rbergomi"].H.dropna()
    if len(Hs):
        E["H_panel"] = dict(n=int(len(Hs)), median=float(Hs.median()), q25=float(Hs.quantile(.25)), q75=float(Hs.quantile(.75)),
                            share_below_0p15=float((Hs < 0.15).mean()), share_below_0p5=float((Hs < 0.5).mean()))
    D["dt"] = D.date.map(_e8_tag_date)
    yr = D.dt.dt.year.mode().iloc[0]; Dy = D[D.dt.dt.year == yr]
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    for k_, m in enumerate(MODELS):
        d_ = Dy[Dy.model == m].sort_values("dt")
        ax[0].plot(d_.dt, d_.rmse_bp, "-", lw=1, color=OKABE[k_ + 2], label=MODEL_LABEL[m])
    ax[0].set_ylabel("fit RMSE (bp of IV)"); ax[0].legend(frameon=False, fontsize=7, ncol=3)
    d_ = Dy[Dy.model == "rbergomi"].sort_values("dt")
    ax[1].plot(d_.dt, d_.H, ".", color=OKABE[4], ms=4, label="point calibration (every day)")
    for tg in tags:
        hk = E.get(f"{tg}|H"); t_ = _e8_tag_date(tg)
        if hk and t_.year == yr:
            ax[1].errorbar([t_], [hk[0]], yerr=[[hk[0] - hk[1]], [hk[2] - hk[0]]], fmt="s", color="k", ms=3, capsize=2)
    ax[1].plot([], [], "s", color="k", ms=3, label="posterior mean, 90% CI")
    ax[1].axhline(0.5, color="gray", ls=":", lw=0.8); ax[1].set_ylabel("Hurst exponent H"); ax[1].legend(frameon=False, fontsize=7)
    ax[1].set_ylim(0, max(0.5, float(np.nanmax(d_.H)) * 1.1) if len(d_) else 0.5)
    fig.suptitle(f"Real SPX surfaces, {yr}: daily calibration error and roughness")
    fig.autofmt_xdate(); save_fig(fig, "fig15_market_timeseries")


def fig_framework():
    fig, ax = plt.subplots(figsize=(10, 3.2)); ax.axis("off")
    boxes = [(0.01, 0.55, "Reference pricers\nHeston / Bates (Fourier)\nrough Bergomi (hybrid MC)"),
             (0.21, 0.55, "Surrogate with constructive\narbitrage-free layer\n(Prop. 1)"),
             (0.41, 0.55, "Split-conformal sup-norm\ncertificate b(θ)=q·u(θ)\n(+ weighted under shift)"),
             (0.61, 0.55, "Certified gate\nb(θ) ≤ κ → surrogate\nelse exact (Prop. 2)"),
             (0.81, 0.55, "Bayesian calibration\ncertificate-aware likelihood\n+ delayed acceptance"),
             (0.61, 0.08, "Point calibration\n(certify-then-refine)"),
             (0.81, 0.08, "Model risk:\nexotics under posterior")]
    for x, y, t in boxes:
        ax.add_patch(plt.Rectangle((x, y), 0.18, 0.36, fc="#eef4fb", ec=OKABE[0], lw=1.2, transform=ax.transAxes))
        ax.text(x + 0.09, y + 0.18, t, ha="center", va="center", fontsize=7.5, transform=ax.transAxes)
    for x in [0.19, 0.39, 0.59, 0.79]:
        ax.annotate("", xy=(x + 0.02, 0.73), xytext=(x, 0.73), xycoords="axes fraction", arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.70, 0.44), xytext=(0.70, 0.55), xycoords="axes fraction", arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.90, 0.44), xytext=(0.90, 0.55), xycoords="axes fraction", arrowprops=dict(arrowstyle="->"))
    ax.text(0.2, 0.98, "offline", transform=ax.transAxes, fontsize=8, color="gray"); ax.text(0.62, 0.98, "online", transform=ax.transAxes, fontsize=8, color="gray")
    save_fig(fig, "fig01_framework")


def param_table():
    rows = []
    for model, m in MODELS.items():
        for n, lo, hi in zip(m["names"], m["lo"], m["hi"]):
            rows.append([MODEL_LABEL[model], n, lo, hi])
    rows.append(["grid", "log-moneyness k", f"{LOGK[0]}", f"{LOGK[-1]} ({NK} strikes)"])
    rows.append(["grid", "maturity T", f"{TGRID[0]}", f"{TGRID[-1]} ({NT} maturities)"])
    rows.append(["spread", "half-spread w(k,T)", "25bp·(1+4|k|)(1+0.02/T)", ""])
    save_table(pd.DataFrame(rows, columns=["Model", "Parameter", "Lower", "Upper"]), "T1_parameters_grid", "Parameter ranges and grid.")


def write_summary(cfg, args, t_start):
    R = RES; L = []
    L.append("# CSC run summary\n")
    L.append(f"preset: {args.preset}   total runtime: {(time.time()-t_start)/60:.1f} min\n")
    L.append("## Headline numbers\n")
    blocks = []
    def blk(f):
        try:
            f()
        except Exception as e:
            L.append(f"  (block skipped: {type(e).__name__}: {e})")
    def b1():
        for m in MODELS:
            iv = R["E1"][f"{m}|pool|iv"]; co = R["E1"][f"{m}|pool|cons"]; pe = R["E1"][f"{m}|pool|ivpen"]
            L.append(f"- {MODEL_LABEL[m]}: surfaces with static arbitrage: IV-MLP {iv['viol8'][0]:.1f}%, +penalty {pe['viol8'][0]:.1f}%, "
                     f"CSC {co['viol8'][0]:.1f}%; IV RMSE (bp): IV-MLP {iv['rmse'][0]:.1f}, +penalty {pe['rmse'][0]:.1f}, CSC {co['rmse'][0]:.1f}.")
    def b2():
        for m in MODELS:
            e = R["E2"][m]
            L.append(f"- {MODEL_LABEL[m]} simultaneous coverage at nominal 0.90: CP-norm {e['CP-norm (GBM)|0.1'][0]:.3f} (median width {e['CP-norm (GBM)|0.1'][1]:.2f} half-spreads), "
                     f"deep ensemble (Bonferroni) {e['Ensemble ±z (Bonferroni)|0.1'][0]:.3f}, pointwise ensemble {e['Ensemble ±z (pointwise)|0.1'][0]:.3f}.")
            s_ = R["E2_shift"][m]
            L.append(f"  hard shift: CP-abs {s_['hard|CP-abs|0.1'][0]:.3f}, CP-norm {s_['hard|CP-norm (GBM)|0.1'][0]:.3f}, weighted {s_['hard|Weighted CP-norm (ours)|0.1'][0]:.3f}.")
    def b3():
        for m in MODELS:
            c = [v for v in R["E3"][f"{m}|prior"] if v[0] == 2.0][0]
            L.append(f"- Gate (κ=2, prior): {100*c[1]:.1f}% reference calls, unsafe {100*c[2]:.2f}% vs {100*c[3]:.1f}% ungated.")
    def b4():
        for r in R["E4"]:
            L.append(f"- Point calibration {MODEL_LABEL[r['model']]} / {r['method']}: median {r['secs']:.3g}s, fit {r['fit']:.2f} spreads, param err {r['param_err']:.3f}")
    def b5():
        nu0 = min(cfg["noise_levels"])
        for m in E5_MODELS:
            a = R["E5"].get(f"{m}|{nu0}|naive", {}); b = R["E5"].get(f"{m}|{nu0}|aware", {}); dd = R["E5"].get(f"{m}|{nu0}|DA", {}); ex = R["E5"].get(f"{m}|{nu0}|exact", {})
            line = f"- {MODEL_LABEL[m]} posterior 90% CI coverage at noise {nu0}: plug-in {a.get('cov90', np.nan):.2f}, certificate-aware {b.get('cov90', np.nan):.2f}"
            if dd:
                line += (f", exact {ex.get('cov90'):.2f}, DA {dd.get('cov90'):.2f} (KS vs exact {dd.get('ks_vs_exact'):.3f}; "
                         f"ESS/1000 reference calls DA {dd.get('ess_per_1000_calls'):.1f} vs exact {ex.get('ess_per_1000_calls'):.1f})")
            L.append(line)
    def b8():
        hp = R.get("E8", {}).get("H_panel")
        if hp:
            L.append(f"- Real SPX panel: {hp['n']} days, Hurst H median {hp['median']:.3f} (IQR {hp['q25']:.3f}-{hp['q75']:.3f}), "
                     f"H<0.15 on {100*hp['share_below_0p15']:.0f}% of days")
        for k, v in R.get("E8", {}).items():
            if not k.startswith("paired|"): continue
            L.append(f"- {k}: median diff {v['median_diff_bp']:+.1f} bp, rough Bergomi better on {100*v['win']:.0f}% of {v['n']} days, Wilcoxon p={v['p']:.2g}")
        for k, v in R.get("E8", {}).items():
            if "|" not in k or k.startswith("paired|") or k.endswith("|H") or not isinstance(v, dict) or "rmse_bp" not in v: continue
            L.append(f"- Real {k}: fit RMSE {v['rmse_bp']:.1f} bp ({v['fit_all']:.2f} half-spreads), model-error sd {v['sigma_model_bp']:.1f} bp, R-hat {v['rhat']:.3f}")
    def b6():
        L.append(f"- Rough market: posterior H mean {R['E6']['H_post'][0]:.3f}, 90% CI [{R['E6']['H_post'][1]:.3f}, {R['E6']['H_post'][2]:.3f}] (true 0.07); "
                 "short-maturity fit RMSE with reference pricer (half-spreads): " + ", ".join(f"{MODEL_LABEL[m]} {R['E6'][m]['fit_short']:.2f}" for m in MODELS))
        for k, v in R.get("E6_exotics", {}).items():
            L.append(f"  - {k}: mean {1e4*v['mean']:.1f}bp [{1e4*v['q5']:.1f},{1e4*v['q95']:.1f}] vs truth {1e4*v['truth']:.1f}bp")
    for f in [b1, b2, b3, b4, b5, b6, b8]:
        blk(f)
    L.append("\n## Files\n- tables/: T0-T11 as .csv and .tex\n- figures/: fig01-fig14 as .png and .pdf\n- results.json: every number\n- log.txt: full log\n")
    L.append("\n## Real market data (E8)\nBuild CSVs with fetch_spx.py (columns T, k, iv, half_spread on the model grid), "
             "then run with --market-csv 'spx_*.csv'. Results: tables T10/T11, figures fig14_market_*.\n")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L))
    LOG("\n".join(L))


def main():
    global OUT, LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="quick", choices=list(PRESETS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--only", default="")
    ap.add_argument("--market-csv", default=None, help="real-surface CSV(s) from fetch_spx.py; comma list or glob, e.g. 'spx_*.csv'")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--market-full-every", type=int, default=10, help="E8: full posterior on every n-th date (others: point fit only)")
    args = ap.parse_args()
    cfg = PRESETS[args.preset]
    OUT = args.out or f"csc_out_{args.preset}"
    for d in ["data", "models", "figures", "tables"]:
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    LOG = Logger(os.path.join(OUT, "log.txt"))
    t_start = time.time()
    LOG(f"CSC pipeline, preset={args.preset}, workers={args.workers}, out={OUT}")
    only = set(x.strip() for x in args.only.split(",") if x.strip())
    run = lambda e: (not only) or (e in only)
    data = {m: load_or_make_data(m, cfg, OUT, args.workers, args.force) for m in MODELS}
    surs, info = {}, {}
    for m in MODELS:
        surs[m], info[m], _ = get_surrogates(m, data[m], cfg, args.force, args.workers)
    param_table(); fig_framework()
    if run("E0"): E0_verification(data, cfg)
    if run("E1"): E1_accuracy(data, surs, cfg)
    CERT = E2_conformal(data, surs, cfg)
    if run("E3"): E3_gate(data, CERT, cfg)
    if run("E4") or run("E7"): E4_point_calibration(data, CERT, cfg, args.workers)
    if run("E5"): E5_bayesian(data, CERT, cfg)
    if run("E6"): E6_misspecification(data, CERT, cfg, args.workers)
    if run("E7"): E7_cost(data, info, cfg)
    if args.market_csv:
        paths = []
        for p_ in args.market_csv.split(","):
            paths += sorted(__import__("glob").glob(p_.strip()))
        E8_market(paths, CERT, cfg, full_every=args.market_full_every, force=args.force)
    rp = os.path.join(OUT, "results.json")
    if only and os.path.exists(rp):
        try:
            old = json.load(open(rp)); old.update(RES); RES.clear(); RES.update(old)
        except Exception:
            pass
    json.dump(RES, open(rp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_summary(cfg, args, t_start)
    LOG("done.")


if __name__ == "__main__":
    main()
