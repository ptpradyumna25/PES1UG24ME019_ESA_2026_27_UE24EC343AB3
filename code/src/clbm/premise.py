"""Premise diagnostics on the reference LBE alone (no Carleman series): does a vortex pair actually translate?

Tracker: at sampled times the vorticity is computed spectrally; the extremum of the positive vortex is located
(parabolic sub-grid refinement) and the centroid of its core (omega > omega_max/2, connected window around the
extremum) is computed. Displacements are accumulated with periodic unwrapping from sample to sample.

Usage: python -m clbm.premise   -> data/raw_premise/<id>.json (resumable; parameters and code hash are checked)
"""
import hashlib
import json
import os
import sys

import numpy as np

from . import jobs as J
from . import model as M
from . import series as S
from .runner import ROOT, payload_hash, resolve_params

OUT = os.path.join(ROOT, "data", "raw_premise")
NSAMP = 64


def code_hash():
    h = hashlib.sha256()
    for fn in ("model.py", "series.py", "flows_extra.py", "premise.py"):
        with open(os.path.join(os.path.dirname(__file__), fn), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def _refine(w, i, j):
    """Sub-grid position of the maximum of w near (i, j) by one-dimensional parabolic fits (periodic)."""
    Nx, Ny = w.shape
    out = []
    for a, b, c in ((w[(i - 1) % Nx, j], w[i, j], w[(i + 1) % Nx, j]), (w[i, (j - 1) % Ny], w[i, j], w[i, (j + 1) % Ny])):
        den = a - 2 * b + c
        out.append(0.0 if den == 0 else 0.5 * (a - c) / den)
    return i + out[0], j + out[1]


def locate(w, guess=None, half=None):
    """Extremum and core centroid of the positive vortex. guess: previous position (searches within +-half)."""
    Nx, Ny = w.shape
    if guess is None:
        i, j = np.unravel_index(np.argmax(w), w.shape)
    else:
        gi, gj = int(round(guess[0])) % Nx, int(round(guess[1])) % Ny
        ii = (gi + np.arange(-half, half + 1)) % Nx
        jj = (gj + np.arange(-half, half + 1)) % Ny
        sub = w[np.ix_(ii, jj)]
        a, b = np.unravel_index(np.argmax(sub), sub.shape)
        i, j = int(ii[a]), int(jj[b])
    wmax = w[i, j]
    pi, pj = _refine(w, i, j)
    h = half or min(Nx, Ny) // 4
    di, dj = np.arange(-h, h + 1), np.arange(-h, h + 1)
    sub = w[np.ix_((i + di) % Nx, (j + dj) % Ny)]
    core = np.where(sub > 0.5 * wmax, sub, 0.0)
    tot = core.sum()
    ci = i + (core.sum(axis=1) * di).sum() / tot
    cj = j + (core.sum(axis=0) * dj).sum() / tot
    return (pi, pj), (ci, cj), float(wmax)


def unwrap_path(pts, Nx, Ny):
    """Cumulative displacement of a sequence of positions on a periodic Nx x Ny lattice (minimum-image steps)."""
    pts = np.array(pts, float)
    d = np.diff(pts, axis=0)
    d[:, 0] = (d[:, 0] + Nx / 2) % Nx - Nx / 2
    d[:, 1] = (d[:, 1] + Ny / 2) % Ny - Ny / 2
    return np.vstack([[0.0, 0.0], np.cumsum(d, axis=0)])


def track(flow, p, nsamp=NSAMP):
    Nx, Ny, T, tau = p["Nx"], p["Ny"], p["T"], p["tau"]
    g = M.initial_state(flow, p)
    kv = S._kvec(Nx, Ny)
    samp = set(np.unique(np.round(np.linspace(0, T, min(T + 1, nsamp + 1))).astype(int)).tolist())
    half = max(3, Nx // 8)
    ts, peak, cen, wm = [], [], [], []
    prev = None
    for t in range(T + 1):
        if t in samp:
            _, ux, uy = M.moments(g)
            w = S.vorticity(ux, uy, kv)
            pk, cc, wmax = locate(w, prev, half)
            prev = cc
            ts.append(t); peak.append(pk); cen.append(cc); wm.append(wmax)
        if t < T:
            g = M.lbe_step(g, tau)

    cp, cc = unwrap_path(peak, Nx, Ny), unwrap_path(cen, Nx, Ny)
    return dict(t=ts, peak_dx=cp[:, 0].tolist(), peak_dy=cp[:, 1].tolist(), core_dx=cc[:, 0].tolist(),
                core_dy=cc[:, 1].tolist(), wmax=wm,
                core_disp_end=float(np.hypot(*cc[-1])), core_disp_max=float(np.hypot(cc[:, 0], cc[:, 1]).max()),
                peak_disp_end=float(np.hypot(*cp[-1])))


def sigma_lattice(flow, Nx):
    sig = flow.get("sigma", np.pi / 5)
    return sig * Nx / (2 * np.pi)


def job_list():
    fam = dict(J.FAMILY); fam.update(J.EXTRA_FAMILY)
    keys = ["dipole_lit", "ctr_s2", "ctr_s38", "ctr_s4", "ctr_s4_thin", "monopole", "lamb_s4", "lamb_s2"]
    jobs = [dict(label=k, flow=fam[k][1], rule=J.free(Re)) for k in keys for Re in J.RE_FREE2]
    jobs += [dict(label="dipole_paper", flow=J.DIP, rule=J.paper(Re)) for Re in J.RE_NORM]     # [1] rule, incl. odd N_x
    for jb in jobs:
        jb["id"] = hashlib.sha1(json.dumps(dict(flow=jb["flow"], rule=jb["rule"]), sort_keys=True).encode()).hexdigest()[:12]
    return jobs


def main():
    os.makedirs(OUT, exist_ok=True)
    ch = code_hash()
    n_run = 0
    for jb in job_list():
        fn = os.path.join(OUT, jb["id"] + ".json")
        if os.path.exists(fn):
            d = json.load(open(fn))
            if d["flow"] == jb["flow"] and d["rule"] == jb["rule"] and d["code_hash"] == ch \
                    and d["payload_sha256"] == payload_hash(d["payload"]):
                continue
        p = resolve_params(jb["rule"])
        res = track(jb["flow"], p)
        res["sigma_lattice"] = float(sigma_lattice(jb["flow"], p["Nx"]))
        payload = dict(params=p, result=res)
        with open(fn + ".tmp", "w") as f:
            json.dump(dict(id=jb["id"], label=jb["label"], flow=jb["flow"], rule=jb["rule"], payload=payload,
                           payload_sha256=payload_hash(payload), code_hash=ch), f)
        os.replace(fn + ".tmp", fn)
        n_run += 1
    print(f"premise: {len(job_list())} jobs, {n_run} computed now")


if __name__ == "__main__":
    sys.exit(main())
