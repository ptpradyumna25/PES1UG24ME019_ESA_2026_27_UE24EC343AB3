"""Flows added after the numerics were frozen (conventions.md C-10). model.py is left untouched: this module wraps
model.flow_field so that the additional names resolve; all other names fall through to the original function.

lamb: pair(s) of Gaussian-VORTICITY vortices, omega = sum_i sign_i exp(-|r - r_i|^2 / (2 sigma^2)) (periodic images
summed), velocity from a periodic spectral Poisson solve (lap psi = -omega, u = (psi_y, -psi_x)).
"""
import math
import numpy as np
from . import model as M

EXTRA = ("lamb",)
_orig_flow_field = M.flow_field


def lamb_field(flow, Nx, Ny):
    X, Y = M.grid(Nx, Ny)
    sig = flow["sigma"]
    w = np.zeros_like(X)
    for sgn, x0, y0 in flow["blobs"]:
        for i in range(-2, 3):
            for j in range(-2, 3):
                w += sgn * np.exp(-((X - x0 - 2 * math.pi * i) ** 2 + (Y - y0 - 2 * math.pi * j) ** 2) / (2 * sig * sig))
    w -= w.mean()
    kx = np.fft.fftfreq(Nx, d=1.0 / Nx)[:, None]
    ky = np.fft.fftfreq(Ny, d=1.0 / Ny)[None, :]
    k2 = kx ** 2 + ky ** 2
    k2[0, 0] = 1.0
    psi_h = np.fft.fft2(w) / k2
    psi_h[0, 0] = 0.0
    ux = np.fft.ifft2(1j * ky * psi_h).real
    uy = np.fft.ifft2(-1j * kx * psi_h).real
    return ux, uy


def flow_field(flow, Nx, Ny):
    if flow["name"] != "lamb":
        return _orig_flow_field(flow, Nx, Ny)
    ux, uy = lamb_field(flow, Nx, Ny)
    norm = flow.get("norm", "max")
    if norm == "max":
        m = np.sqrt(ux ** 2 + uy ** 2).max()
        ux, uy = ux / m, uy / m
    elif norm != "none":
        raise ValueError(norm)
    return ux, uy


M.flow_field = flow_field
