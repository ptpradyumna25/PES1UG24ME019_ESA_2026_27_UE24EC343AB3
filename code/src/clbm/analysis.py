"""Analysis of stored runs: threshold detection (conventions.md C-05), fits, descriptors, premise diagnostics.

Pure functions on plain arrays so that they can be unit-tested with synthetic data (tests/test_analysis.py).
"""
import glob
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EPS_FLOOR = 1e-11          # C-05.1: errors below this are unresolved (round-off level)
MARGINAL_RATIO = 1.1       # C-05.3
AGGS = ("eps_max", "eps_end", "eps_mean", "eps_late", "epsrel_max", "epsrms_max")


# ----------------------------------------------------------------------------------------------- loading
def load_all(raw_dir=None):
    recs = []
    for fn in sorted(glob.glob(os.path.join(raw_dir or os.path.join(ROOT, "data", "raw"), "*.json"))):
        with open(fn) as f:
            d = json.load(f)
        recs.append(dict(id=d["id"], flow=d["job"]["flow"], rule=d["job"]["rule"], p=d["payload"]["params"],
                         r=d["payload"]["result"], meta=d["meta"]))
    return recs


def sweep(recs, flow, **rule):
    """Runs with exactly this flow dict and whose rule matches all given key/values, sorted by Re."""
    out = [x for x in recs if x["flow"] == flow and all(_eq(x["rule"].get(k), v) for k, v in rule.items())]
    return sorted(out, key=lambda x: x["p"]["Re"])


def _eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) <= 1e-12 * max(abs(a), abs(b), 1.0)
    return a == b


def table(sw, agg="eps_max"):
    """Re array and eps[Re index, order index] for a sweep; invalid (non-finite) runs are dropped and returned."""
    ok = [x for x in sw if x["r"]["status"] == "ok"]
    bad = [x["p"]["Re"] for x in sw if x["r"]["status"] != "ok"]
    Re = np.array([x["p"]["Re"] for x in ok])
    eps = np.array([x["r"][agg] for x in ok]) if ok else np.zeros((0, 0))
    return Re, eps, bad


# ----------------------------------------------------------------------------------------------- crossings
def upward_crossings(x, f):
    """Upward zero crossings of f(x) on a grid. NaN entries are skipped (neighbours are the nearest valid points).

    Returns dict: crossings = list of (x_lo, x_hi, x_interp) with f(x_lo) <= 0 < f(x_hi), x_interp from linear
    interpolation of f in ln x; n_valid; start_above (f > 0 at the first valid point); end_above; fmax_after_first.
    """
    x = np.asarray(x, float); f = np.asarray(f, float)
    v = np.isfinite(f)
    xv, fv = x[v], f[v]
    cr = []
    for i in range(len(xv) - 1):
        if fv[i] <= 0.0 < fv[i + 1]:
            w = (0.0 - fv[i]) / (fv[i + 1] - fv[i])
            cr.append((float(xv[i]), float(xv[i + 1]), float(math.exp(math.log(xv[i]) + w * math.log(xv[i + 1] / xv[i])))))
    out = dict(crossings=cr, n_valid=int(v.sum()), start_above=bool(len(fv) and fv[0] > 0), end_above=bool(len(fv) and fv[-1] > 0),
               x_min=float(xv[0]) if len(xv) else None, x_max=float(xv[-1]) if len(xv) else None, fmax_after_first=None)
    if cr:
        out["fmax_after_first"] = float(fv[xv >= cr[0][1]].max())
    return out


def classify(c):
    """Summarise a crossing record per C-05.3/4.

    kind: 'crossing' (bracket lo, hi, interp given), 'bound_above' (no crossing: threshold > x_max),
          'below_range' (f > 0 already at x_min: threshold < x_min), 'none_valid'.
    persistent: (lo, hi, interp) of the last upward crossing if the sweep ends above, else None.
    marginal: more than one upward crossing, or exp(fmax) after the first crossing < MARGINAL_RATIO.
    """
    if c["n_valid"] == 0:
        return dict(kind="none_valid", first=None, persistent=None, marginal=False, n_cross=0, x_max=None, x_min=None)
    cr = c["crossings"]
    if not cr:
        kind = "below_range" if c["start_above"] and c["end_above"] else "bound_above"
        # f > 0 at the start but <= 0 at the end without any upward crossing: error falls back below; treat as bound
        return dict(kind=kind, first=None, persistent=None, marginal=bool(c["start_above"] and not c["end_above"]),
                    n_cross=0, x_max=c["x_max"], x_min=c["x_min"])
    marginal = len(cr) > 1 or math.exp(c["fmax_after_first"]) < MARGINAL_RATIO or c["start_above"]
    return dict(kind="crossing", first=cr[0], persistent=cr[-1] if c["end_above"] else None, marginal=bool(marginal),
                n_cross=len(cr), x_max=c["x_max"], x_min=c["x_min"])


def log_ratio(eps, n, floor=EPS_FLOOR):
    """ln(eps_{n+1}/eps_n) per Re for pair n (1-based); NaN where either member is unresolved (C-05.1)."""
    a, b = eps[:, n - 1], eps[:, n]
    out = np.full(len(a), np.nan)
    ok = (a >= floor) & (b >= floor) & np.isfinite(a) & np.isfinite(b)
    out[ok] = np.log(b[ok] / a[ok])
    return out


def pair_threshold(Re, eps, n, floor=EPS_FLOOR):
    return classify(upward_crossings(Re, log_ratio(eps, n, floor)))


def gamma_fit(eps_row, M, floor=EPS_FLOOR):
    """Least-squares slope of ln eps_N vs N over N = 1..M ([1], Eq. 134) and RMS residual of ln eps. NaN if unresolved."""
    e = np.asarray(eps_row[:M], float)
    if not (np.all(np.isfinite(e)) and np.all(e >= floor)):
        return float("nan"), float("nan")
    N = np.arange(1, M + 1)
    A = np.vstack([N, np.ones(M)]).T
    coef, *_ = np.linalg.lstsq(A, np.log(e), rcond=None)
    res = np.log(e) - A @ coef
    return float(coef[0]), float(np.sqrt((res ** 2).mean()))


def gamma_threshold(Re, eps, M, floor=EPS_FLOOR):
    g = np.array([gamma_fit(row, M, floor)[0] for row in eps])
    return classify(upward_crossings(Re, g)), g


def band(Re, eps, M, floor=EPS_FLOOR):
    """T_first(M) and T_all(M) of C-05.5 from the pairs n = 1..M-1.

    T_first: lowest first-crossing bracket among the pairs (None if no pair crosses; then bound = Re_max);
             if some pair is already above at Re_min, T_first is 'below_range'.
    T_all: highest persistent bracket if every pair has a persistent crossing or starts and ends above; else None.
    """
    P = {n: pair_threshold(Re, eps, n, floor) for n in range(1, M)}
    firsts = [(p["first"], n) for n, p in P.items() if p["kind"] == "crossing"]
    started_above = [n for n, p in P.items() if p["kind"] == "below_range"]
    t_first = None
    if started_above:
        t_first = dict(kind="below_range", pair=started_above[0], x_min=float(Re[0]))
    elif firsts:
        f, n = min(firsts, key=lambda t: t[0][1])
        t_first = dict(kind="crossing", bracket=f, pair=n)
    else:
        t_first = dict(kind="bound_above", x_max=float(Re[-1]))
    pers = []
    for n, p in P.items():
        if p["kind"] == "crossing" and p["persistent"] is not None:
            pers.append((p["persistent"], n))
        elif p["kind"] == "below_range":
            pers.append(((None, float(Re[0]), None), n))
        else:
            pers = None
            break
    if pers is None:
        t_all = dict(kind="bound_above", x_max=float(Re[-1]))
    else:
        f, n = max(pers, key=lambda t: t[0][1])
        t_all = dict(kind="crossing", bracket=f, pair=n)
    return dict(pairs=P, T_first=t_first, T_all=t_all)


def n_opt(eps, floor=EPS_FLOOR):
    """Order with the smallest error for each Re (1-based)."""
    return np.argmin(np.where(np.isfinite(eps), eps, np.inf), axis=1) + 1


def loglog_slope(x, y):
    x = np.log(np.asarray(x, float)); y = np.log(np.asarray(y, float))
    A = np.vstack([x, np.ones(len(x))]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0])


def spearman(a, b):
    """Spearman rank correlation with average ranks for ties."""
    def rank(v):
        v = np.asarray(v, float)
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for val in np.unique(v):
            m = v == val
            r[m] = r[m].mean()
        return r
    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------------------------- descriptors
def descriptors(flow, N=256):
    """Shape numbers of the initial field (max-normalised, L = 2 pi, spectral derivatives); conventions C-07 P6."""
    from . import model as M
    f = dict(flow); f["norm"] = "max"; f.pop("amp", None)
    ux, uy = M.flow_field(f, N, N)
    k = np.fft.fftfreq(N, d=1.0 / N)            # integer wavenumbers = physical wavenumbers for L = 2 pi
    kx, ky = k[:, None], k[None, :]
    k2 = kx ** 2 + ky ** 2
    fx, fy = np.fft.fft2(ux), np.fft.fft2(uy)
    d = lambda F, kk: np.fft.ifft2(1j * kk * F).real
    ax = ux * d(fx, kx) + uy * d(fx, ky)
    ay = ux * d(fy, kx) + uy * d(fy, ky)
    Ax, Ay = np.fft.fft2(ax), np.fft.fft2(ay)
    k2s = np.where(k2 == 0, 1.0, k2)
    div = (kx * Ax + ky * Ay) / k2s
    sx, sy = np.fft.ifft2(Ax - kx * div).real, np.fft.ifft2(Ay - ky * div).real     # solenoidal part P[(u.grad)u]
    lx, ly = np.fft.ifft2(-k2 * fx).real, np.fft.ifft2(-k2 * fy).real
    l2 = lambda a, b: math.sqrt(float((a ** 2 + b ** 2).mean()))
    L = 2 * math.pi
    adv_s, adv_all, lap, urms = l2(sx, sy), l2(ax, ay), l2(lx, ly), l2(ux, uy)
    # compressible (non-solenoidal) fraction of the initial field itself
    dv = (kx * fx + ky * fy) / k2s
    cx, cy = np.fft.ifft2(kx * dv).real, np.fft.ifft2(ky * dv).real
    return dict(chi_rms=urms, chi_AV=adv_s / (L * lap), A_adv=L * adv_s / urms, sol_frac_adv=(adv_s / adv_all if adv_all > 0 else 0.0),
                init_comp_frac=(l2(cx, cy) / urms) ** 2)


# ----------------------------------------------------------------------------------------------- premise diagnostics
def centroid_displacement(rec):
    """Displacement of the positive-vorticity centroid (lattice units), periodic-aware: max over samples and final."""
    s, p = rec["r"]["sampled"], rec["p"]
    cx, cy = np.array(s["cx"], float), np.array(s["cy"], float)
    dx = (cx - cx[0] + p["Nx"] / 2) % p["Nx"] - p["Nx"] / 2
    dy = (cy - cy[0] + p["Ny"] / 2) % p["Ny"] - p["Ny"] / 2
    dist = np.hypot(dx, dy)
    return float(np.nanmax(dist)), float(dist[-1])
