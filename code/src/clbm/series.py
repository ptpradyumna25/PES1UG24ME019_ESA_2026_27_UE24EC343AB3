"""Truncated discrete Carleman embedding of the shifted D2Q9 LBE, evaluated through the amplitude series.

Identity (Orange report, App. B; re-verified for D2Q9 in tests/ and audit/): because the LBE map
Phi(g) = S[(I+F1) g + F2 (g x g)] is polynomial with Phi(0) = 0, the first block y_1 of the order-N_C truncated
embedding equals sum_{n=1..N_C} c_n(t), where c_n is the degree-n homogeneous part of Phi^t(s g_0) in s:

    c_n(t+1) = S[(I+F1) c_n(t) + sum_{p+q=n} F2(c_p(t) x c_q(t))],   c_1(0) = g_0,  c_{n>1}(0) = 0.

F2 depends on its arguments only through their velocities, so the bilinear sum needs only
Pi_n^{ab} = sum_{p+q=n} u_p^a u_q^b.
"""
import numpy as np
from . import model as M


def series_step(c, tau, mom=None):
    """Advance all orders c[n, m, x, y] (n = 0..N-1 <-> order n+1) by one collide+stream step, in place.

    mom = (rho, ux, uy) of c may be passed in to avoid recomputing the moments."""
    N = c.shape[0]
    rho, ux, uy = M.moments(c) if mom is None else mom
    pxx = np.zeros_like(ux); pxy = np.zeros_like(ux); pyy = np.zeros_like(ux)
    for n in range(1, N):  # order n+1 collects pairs (p, q) with p + q = n + 1, p, q >= 1
        pxx[n] = np.einsum("pxy,pxy->xy", ux[:n], ux[n - 1::-1])
        pyy[n] = np.einsum("pxy,pxy->xy", uy[:n], uy[n - 1::-1])
        pxy[n] = np.einsum("pxy,pxy->xy", ux[:n], uy[n - 1::-1])
    tr = pxx + pyy
    w = 1.0 / tau
    for m in range(M.Q):
        ex, ey = float(M.E[m, 0]), float(M.E[m, 1])
        eq = rho + 3.0 * (ex * ux + ey * uy) + 4.5 * (ex * ex * pxx + 2 * ex * ey * pxy + ey * ey * pyy) - 1.5 * tr
        c[:, m] += w * (M.W[m] * eq - c[:, m])
    return M.stream(c)


def _kvec(Nx, Ny):
    kx = 2 * np.pi * np.fft.fftfreq(Nx)[:, None]
    ky = 2 * np.pi * np.fft.fftfreq(Ny)[None, :]
    k2 = kx ** 2 + ky ** 2
    k2[0, 0] = 1.0
    return kx, ky, k2


def helmholtz(ux, uy, kv):
    """Spectral Helmholtz split of a periodic field (leading axes arbitrary): returns compressible part (cx, cy)."""
    kx, ky, k2 = kv
    fx, fy = np.fft.fft2(ux), np.fft.fft2(uy)
    div = (kx * fx + ky * fy) / k2
    return np.fft.ifft2(kx * div).real, np.fft.ifft2(ky * div).real


def vorticity(ux, uy, kv):
    kx, ky, _ = kv
    return np.fft.ifft2(1j * kx * np.fft.fft2(uy) - 1j * ky * np.fft.fft2(ux)).real


def _centroid(wp, Nx, Ny):
    """Periodic (circular-mean) centroid of a non-negative field, in lattice units."""
    tot = wp.sum()
    if tot <= 0:
        return float("nan"), float("nan")
    zx = (wp.sum(axis=1) * np.exp(2j * np.pi * np.arange(Nx) / Nx)).sum()
    zy = (wp.sum(axis=0) * np.exp(2j * np.pi * np.arange(Ny) / Ny)).sum()
    return float(np.angle(zx) % (2 * np.pi) * Nx / (2 * np.pi)), float(np.angle(zy) % (2 * np.pi) * Ny / (2 * np.pi))


def run(flow, p, Nmax=12, nsamp=128):
    """Reference LBE run and Carleman series for orders 1..Nmax over t = 0..T.

    Error at time t and order N: e_N(t) = (1/N_sites) sum_r |u~_N(r,t) - u(r,t)|_2 / u_ini   ([1], Eqs. 126-129).
    Aggregates over t = 1..T: eps_max (base metric, Eq. 127), eps_end (t = T), eps_mean, eps_late (max over
    t >= T/2), epsrel_* (normalised by the current mean speed instead of u_ini), epsrms_max (root-mean-square
    over sites instead of the mean).
    Returns a dict of plain Python numbers/lists (aggregates over all t = 1..T; diagnostics at sampled times).
    """
    Nx, Ny, T, tau, u_ini = p["Nx"], p["Ny"], p["T"], p["tau"], p["u_ini"]
    g = M.initial_state(flow, p)
    c = np.zeros((Nmax, M.Q, Nx, Ny))
    c[0] = g
    kv = _kvec(Nx, Ny)
    samp = set(np.unique(np.round(np.linspace(0, T, min(T + 1, nsamp + 1))).astype(int)).tolist())
    _, u0x, u0y = M.moments(g)
    n00 = float((u0x ** 2 + u0y ** 2).sum())
    mass0, momx0, momy0 = float(g.sum()), float(u0x.sum()), float(u0y.sum())
    emax = np.zeros(Nmax); tmax = np.zeros(Nmax, dtype=int); esum = np.zeros(Nmax); elate = np.zeros(Nmax)
    erel_max = np.zeros(Nmax); erms_max = np.zeros(Nmax); eend = np.zeros(Nmax); erel_end = np.zeros(Nmax)
    gnorm_max = float(np.sqrt((g ** 2).sum())); gnorm0 = gnorm_max
    cons = 0.0
    S = dict(t=[], e=[], e_comp=[], e_sol=[], term=[], y1norm=[], ekin=[], ecomp_frac=[], a=[], r=[], cx=[], cy=[],
             wmax=[], umax=[], gnorm=[])
    status = "ok"; t_fail = None
    for t in range(T + 1):
        rho_g, ux, uy = M.moments(g)
        crho, cux, cuy = M.moments(c)
        if not (np.isfinite(cux).all() and np.isfinite(ux).all()):
            status, t_fail = "nonfinite", t
            break
        px, py = np.cumsum(cux, axis=0), np.cumsum(cuy, axis=0)
        dx, dy = px - ux, py - uy
        d2 = dx * dx + dy * dy
        e = np.sqrt(d2).mean(axis=(1, 2)) / u_ini
        speed_mean = float(np.sqrt(ux * ux + uy * uy).mean())
        gn = float(np.sqrt((g ** 2).sum()))
        gnorm_max = max(gnorm_max, gn)
        cons = max(cons, abs(float(g.sum()) - mass0), abs(float(ux.sum()) - momx0), abs(float(uy.sum()) - momy0))
        if t >= 1:
            upd = e > emax
            emax[upd] = e[upd]; tmax[upd] = t
            esum += e
            if 2 * t >= T:
                elate = np.maximum(elate, e)
            erel_max = np.maximum(erel_max, e * u_ini / speed_mean)
            erms_max = np.maximum(erms_max, np.sqrt(d2.mean(axis=(1, 2))) / u_ini)
            if t == T:
                eend = e.copy(); erel_end = e * u_ini / speed_mean
        if t in samp:
            S["t"].append(t); S["e"].append(e.tolist())
            ecx, ecy = helmholtz(dx, dy, kv)
            S["e_comp"].append((np.sqrt(ecx ** 2 + ecy ** 2).mean(axis=(1, 2)) / u_ini).tolist())
            S["e_sol"].append((np.sqrt((dx - ecx) ** 2 + (dy - ecy) ** 2).mean(axis=(1, 2)) / u_ini).tolist())
            S["term"].append((np.sqrt(cux ** 2 + cuy ** 2).mean(axis=(1, 2)) / u_ini).tolist())
            S["y1norm"].append(np.sqrt((np.cumsum(c, axis=0) ** 2).sum(axis=(1, 2, 3))).tolist())
            ek = float((ux ** 2 + uy ** 2).sum())
            gcx, gcy = helmholtz(ux, uy, kv)
            S["ekin"].append(ek / n00)
            S["ecomp_frac"].append(float((gcx ** 2 + gcy ** 2).sum()) / ek if ek > 0 else 0.0)
            a = float((ux * u0x + uy * u0y).sum()) / n00
            S["a"].append(a)
            S["r"].append(float(np.sqrt(((ux - a * u0x) ** 2 + (uy - a * u0y) ** 2).sum() / n00)))
            w = vorticity(ux, uy, kv)
            cx, cy = _centroid(np.maximum(w, 0.0), Nx, Ny)
            S["cx"].append(cx); S["cy"].append(cy); S["wmax"].append(float(np.abs(w).max()))
            S["umax"].append(float(np.sqrt(ux ** 2 + uy ** 2).max())); S["gnorm"].append(gn)
        if t == T:
            break
        g = M.lbe_step(g, tau)
        c = series_step(c, tau, (crho, cux, cuy))
    nsteps = T if status == "ok" else max(t_fail - 1, 0)
    return dict(status=status, t_fail=t_fail, eps_max=emax.tolist(), t_argmax=tmax.tolist(),
                eps_mean=(esum / max(nsteps, 1)).tolist(), eps_late=elate.tolist(), eps_end=eend.tolist(),
                epsrel_max=erel_max.tolist(), epsrel_end=erel_end.tolist(), epsrms_max=erms_max.tolist(),
                gnorm0=gnorm0, gnorm_max=gnorm_max, conservation_drift=cons,
                u_shape_max=float(np.sqrt(u0x ** 2 + u0y ** 2).max() / u_ini),
                u_shape_rms=float(np.sqrt((u0x ** 2 + u0y ** 2).mean()) / u_ini),
                sampled=S)
