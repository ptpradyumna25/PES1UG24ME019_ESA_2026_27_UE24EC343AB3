"""Shifted incompressible D2Q9 lattice Boltzmann model of Jennings et al. [1] (PRX Quantum 7, 033060).

Lattice units throughout (dx* = dt* = 1, c_s*^2 = 1/3, rho_0 = 1).
State array layout: g[m, ix, iy], m = 0..8 with the velocity ordering E below.
Equations: equilibrium Eq. (44); collision Eq. (43a); streaming Eq. (43b); parameters Eqs. (71a,b), Table IV.
"""
import math
import numpy as np

# Velocity set of [1], Table I: rest; (+-1,0),(0,+-1); (+-1,+-1).
E = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)], dtype=np.int64)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
Q = 9
CEIL_GUARD = 1e-9  # ceil(x - guard): protects exact powers (e.g. 100**1.5) from floating-point round-up


def gceil(x):
    return int(math.ceil(x - CEIL_GUARD))


def params_paper(Re, beta=0.75, u0=1.0, convention="table"):
    """Parameter choice of [1] for D = 2 (Eqs. 66, 69, 71; Table IV).

    N_x = ceil(Re^beta); T* = ceil(Re^{2 beta}/u0); tau = 1/2 + 3 u0/Re;
    u_ini = u0/N_x ("table", reproduces Table IV) or u0*Re^-beta ("eq130", Eq. 130b literally).
    """
    Nx = gceil(Re ** beta)
    T = gceil(Re ** (2 * beta) / u0)
    tau = 0.5 + 3.0 * u0 / Re
    if convention == "table":
        u_ini = u0 / Nx
    elif convention == "eq130":
        u_ini = u0 * Re ** (-beta)
    else:
        raise ValueError(convention)
    return dict(Re=float(Re), Nx=Nx, Ny=Nx, T=T, tau=tau, u_ini=u_ini)


def params_free(Re, Nx, u_ini, Ny=None):
    """Decoupled choice: Re = u_ini*N_x/nu with nu = (tau-1/2)/3; one advection time T* = ceil(N_x/u_ini)."""
    tau = 0.5 + 3.0 * u_ini * Nx / Re
    return dict(Re=float(Re), Nx=int(Nx), Ny=int(Ny or Nx), T=gceil(Nx / u_ini), tau=tau, u_ini=float(u_ini))


def grid(Nx, Ny):
    """Physical coordinates of Eq. (138): r = (-pi + 2 pi rx/Nx, -pi + 2 pi ry/Ny), rx = 0..Nx-1."""
    x = -math.pi + 2 * math.pi * np.arange(Nx) / Nx
    y = -math.pi + 2 * math.pi * np.arange(Ny) / Ny
    return np.meshgrid(x, y, indexing="ij")


def _gauss_grad(X, Y, x0, y0, sig, images):
    """psi = exp(-((x-x0)^2+(y-y0)^2)/(2 sig^2)) and its analytic gradient; images>0 sums periodic copies."""
    psi = np.zeros_like(X); px = np.zeros_like(X); py = np.zeros_like(X)
    for i in range(-images, images + 1):
        for j in range(-images, images + 1):
            dx = X - x0 - 2 * math.pi * i
            dy = Y - y0 - 2 * math.pi * j
            p = np.exp(-(dx * dx + dy * dy) / (2 * sig * sig))
            psi += p; px += -dx / sig ** 2 * p; py += -dy / sig ** 2 * p
    return psi, px, py


def flow_field(flow, Nx, Ny):
    """Dimensionless initial velocity shape u_X(r) on the grid. flow = dict(name=..., **params, norm=...).

    name: tg (Eq. 135a), tgk (Taylor-Green with wavenumber k), kolmo (shear sin y), k5 (|k|^2 = 5 eigenmode pair),
          mix (tg + a * tg(k=2)), dipole (Eqs. 135b-136 literally, images=0), gauss (sum of Gaussian stream-function
          blobs: list of [sign, x0, y0]; sigma; images).
          rand (seeded random band-limited solenoidal field).
    norm: "none" (as written in [1]), "max" (max |u_X| = 1 on the grid) or "rms" (rms speed 1/sqrt(2) on the grid).
    Returns (ux, uy).
    """
    X, Y = grid(Nx, Ny)
    name = flow["name"]
    if name == "tg":
        ux, uy = np.sin(X) * np.cos(Y), -np.cos(X) * np.sin(Y)
    elif name == "tgk":
        k = flow["k"]
        ux, uy = np.sin(k * X) * np.cos(k * Y), -np.cos(k * X) * np.sin(k * Y)
    elif name == "kolmo":
        ux, uy = np.sin(Y), np.zeros_like(X)
    elif name == "k5":  # psi = cos(x+2y) + cos(2x-y); u = (psi_y, -psi_x)
        ux = -2 * np.sin(X + 2 * Y) + np.sin(2 * X - Y)
        uy = np.sin(X + 2 * Y) + 2 * np.sin(2 * X - Y)
    elif name == "mix":
        a = flow["a"]
        ux = np.sin(X) * np.cos(Y) + a * np.sin(2 * X) * np.cos(2 * Y)
        uy = -np.cos(X) * np.sin(Y) - a * np.cos(2 * X) * np.sin(2 * Y)
    elif name in ("dipole", "gauss"):
        if name == "dipole":
            s, sig = flow.get("s", math.pi / 2), flow.get("sigma", math.pi / 5)
            blobs, images = [[1, s, 0.0], [-1, -s, 0.0]], flow.get("images", 0)
        else:
            sig, blobs, images = flow["sigma"], flow["blobs"], flow.get("images", 2)
        ux = np.zeros_like(X); uy = np.zeros_like(X)
        for sgn, x0, y0 in blobs:
            _, px, py = _gauss_grad(X, Y, x0, y0, sig, images)
            ux += sgn * py; uy += -sgn * px
    elif name == "rand":  # seeded random band-limited solenoidal field, psi = sum a_k cos(k.r + phi_k), |k| <= kmax
        rng = np.random.default_rng(flow["seed"])
        kmax = flow.get("kmax", 3)
        ux = np.zeros_like(X); uy = np.zeros_like(X)
        for kx in range(-kmax, kmax + 1):
            for ky in range(0, kmax + 1):
                k2 = kx * kx + ky * ky
                if k2 == 0 or k2 > kmax * kmax or (ky == 0 and kx < 0):
                    continue
                a = rng.standard_normal() / k2
                ph = rng.uniform(0.0, 2 * math.pi)
                sn = np.sin(kx * X + ky * Y + ph)
                ux += -a * ky * sn; uy += a * kx * sn
    else:
        raise ValueError(name)
    norm = flow.get("norm", "none")
    if norm == "max":
        m = np.sqrt(ux ** 2 + uy ** 2).max()
        ux, uy = ux / m, uy / m
    elif norm == "rms":  # rms speed 1/sqrt(2), the value of the Taylor-Green shape
        m = np.sqrt((ux ** 2 + uy ** 2).mean()) * math.sqrt(2.0)
        ux, uy = ux / m, uy / m
    elif norm != "none":
        raise ValueError(norm)
    amp = flow.get("amp", 1.0)
    return amp * ux, amp * uy


def moments(g):
    """delta rho and lattice velocity (Eqs. 41a,b with rho_0 = 1) of g[..., m, x, y] -> arrays [..., x, y]."""
    rho = g.sum(axis=-3)
    ux = g[..., 1, :, :] - g[..., 3, :, :] + g[..., 5, :, :] - g[..., 6, :, :] - g[..., 7, :, :] + g[..., 8, :, :]
    uy = g[..., 2, :, :] - g[..., 4, :, :] + g[..., 5, :, :] + g[..., 6, :, :] - g[..., 7, :, :] - g[..., 8, :, :]
    return rho, ux, uy


def equilibrium(rho, ux, uy):
    """Shifted equilibrium, Eq. (44): g_eq_m = w_m [d_rho + 3 e.u + 9/2 (e.u)^2 - 3/2 u^2]."""
    geq = np.empty((Q,) + ux.shape)
    usq = ux * ux + uy * uy
    for m in range(Q):
        eu = E[m, 0] * ux + E[m, 1] * uy
        geq[m] = W[m] * (rho + 3 * eu + 4.5 * eu * eu - 1.5 * usq)
    return geq


def initial_state(flow, p):
    """Eq. (137): g(r,0) = g_eq(d_rho = 0, u* = u_ini u_X(r))."""
    ux, uy = flow_field(flow, p["Nx"], p["Ny"])
    return equilibrium(np.zeros_like(ux), p["u_ini"] * ux, p["u_ini"] * uy)


def stream(g):
    """Eq. (43b): g_m(r + e_m, t+1) = g_m^C(r, t), periodic. Acts on axes (-2, -1); in place on axis -3 slices."""
    for m in range(1, Q):
        g[..., m, :, :] = np.roll(g[..., m, :, :], shift=(int(E[m, 0]), int(E[m, 1])), axis=(-2, -1))
    return g


def lbe_step(g, tau):
    """One step of the base-paper split: collide (Eq. 43a), then stream (Eq. 43b)."""
    rho, ux, uy = moments(g)
    g = g - (g - equilibrium(rho, ux, uy)) / tau
    return stream(g)
