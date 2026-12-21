"""Independently coded explicit discrete Carleman embedding of the shifted D2Q9 LBE ([1], Eqs. 50-54, 72-88).

Nothing here uses the moment shortcuts or the series of series.py: the collision matrices F1 (d x d) and
F2 (d x d^2) are built entry by entry from Eqs. (53a,b), streaming is the permutation matrix of Eq. (51), and the
Carleman blocks y_k (dense k-way tensors with d^k entries) are advanced with every placement of Eq. (77).
State index: i = (ix*Ny + iy)*9 + m.
"""
import itertools
import numpy as np
import scipy.sparse as sp

E = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
W = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]


def to_vec(g):
    """model layout g[m, ix, iy] -> explicit state vector."""
    return np.ascontiguousarray(np.transpose(g, (1, 2, 0))).reshape(-1)


def velocity(vec, Nx, Ny):
    """Lattice velocity u = sum_m g_m e_m at every site -> array [Nx*Ny, 2]."""
    g = vec.reshape(Nx * Ny, 9)
    e = np.array(E, dtype=float)
    return g @ e


def build(Nx, Ny, tau):
    """Return A = I + F1 (sparse d x d), B = F2 (sparse d x d^2), perm (streaming destination index)."""
    N = Nx * Ny
    d = 9 * N
    G = [[E[a][0] * E[b][0] + E[a][1] * E[b][1] for b in range(9)] for a in range(9)]  # Gram matrix, Eq. (46)
    F1 = np.zeros((9, 9))
    F2 = np.zeros((9, 9, 9))
    for m in range(9):
        for m1 in range(9):
            F1[m, m1] = (W[m] + 3 * W[m] * G[m][m1] - (1.0 if m == m1 else 0.0)) / tau        # Eq. (53a)
            for m2 in range(9):
                F2[m, m1, m2] = (W[m] / tau) * (4.5 * G[m][m1] * G[m][m2] - 1.5 * G[m1][m2])  # Eq. (53b)
    A = sp.kron(sp.identity(N), sp.csr_matrix(np.eye(9) + F1), format="csr")
    rows, cols, vals = [], [], []
    for r in range(N):
        for m in range(9):
            for m1 in range(9):
                for m2 in range(9):
                    v = F2[m, m1, m2]
                    if v != 0.0:
                        rows.append(9 * r + m); cols.append((9 * r + m1) * d + (9 * r + m2)); vals.append(v)
    B = sp.csr_matrix((vals, (rows, cols)), shape=(d, d * d))
    perm = np.empty(d, dtype=np.int64)
    for ix in range(Nx):
        for iy in range(Ny):
            for m in range(9):
                jx, jy = (ix + E[m][0]) % Nx, (iy + E[m][1]) % Ny
                perm[(ix * Ny + iy) * 9 + m] = (jx * Ny + jy) * 9 + m                           # Eq. (51)
    return A, B, perm


def lbe_matrix_step(vec, A, B, perm):
    """g(t+1) = S[(I+F1) g + F2 (g x g)], Eqs. (50a,b)."""
    out = np.empty_like(vec)
    out[perm] = A @ vec + B @ np.kron(vec, vec)
    return out


def carleman_matrix_nc2(A, B, perm):
    """Explicit sparse matrix S C for N_C = 2: [[S A, S B], [0, (S x S)(A x A)]], Eqs. (80), (85)."""
    d = A.shape[0]
    S = sp.csr_matrix((np.ones(d), (perm, np.arange(d))), shape=(d, d))
    top = sp.hstack([S @ A, S @ B])
    bot = sp.hstack([sp.csr_matrix((d * d, d)), sp.kron(S, S, format="csr") @ sp.kron(A, A, format="csr")])
    return sp.vstack([top, bot]).tocsr()


def _apply_placement(T, pattern, A, B, d):
    """Apply one term of C^k_l (Eq. 77) to the l-way tensor T. pattern: tuple of 'A' (uses 1 leg) / 'B' (2 legs)."""
    for op in pattern:
        if op == "A":
            rest = T.shape[1:]
            T = (A @ T.reshape(d, -1)).reshape((d,) + rest)
        else:
            rest = T.shape[2:]
            T = (B @ T.reshape(d * d, -1)).reshape((d,) + rest)
        T = np.moveaxis(T, 0, -1)
    return T


def carleman_tensor_run(vec0, Nx, Ny, tau, NC, T):
    """Order-NC truncated embedding with dense tensors y_1..y_NC; returns list of y_1(t), t = 0..T."""
    A, B, perm = build(Nx, Ny, tau)
    d = vec0.size
    y = [None, vec0.copy()]
    for k in range(2, NC + 1):
        y.append(np.multiply.outer(y[k - 1], vec0))
    out = [y[1].copy()]
    for _ in range(T):
        new = [None]
        for k in range(1, NC + 1):
            acc = np.zeros((d,) * k)
            for l in range(k, min(2 * k, NC) + 1):
                base = ("B",) * (l - k) + ("A",) * (2 * k - l)
                for pattern in sorted(set(itertools.permutations(base))):
                    acc += _apply_placement(y[l], pattern, A, B, d)
            for ax in range(k):  # streaming S on every leg
                moved = np.empty_like(acc)
                idx = [slice(None)] * k
                idx[ax] = perm
                moved[tuple(idx)] = acc
                acc = moved
            new.append(acc)
        y = new
        out.append(y[1].copy())
    return out
