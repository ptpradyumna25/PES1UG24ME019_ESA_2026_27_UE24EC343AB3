"""Job definitions: every stored result is regenerable from this file (no orphan points).

A job is (flow, rule, Nmax). Its id is a hash of that content, so the same physical run requested by several groups
is computed once. Groups are named views used by the analysis.
"""
import hashlib
import json
import math

NMAX = 12
PI = math.pi
SIG = PI / 5

# Re values of the N_C = 1 Taylor-Green markers of [1], Fig. 5 (extracted; see fig5.py)
RE_FIG5 = [10, 12, 14, 15, 16, 18, 20, 22, 24, 25, 26, 28, 30] + list(range(35, 101, 5)) + list(range(110, 251, 10))
RE_EXT34 = [300, 350, 400, 450, 500, 600, 700, 800, 1000]
RE_HALF = sorted(set(round(10 * 2 ** (k / 4)) for k in range(35)) | {4000})
RE_FREE = [round(25 * 2 ** (k / 4)) for k in range(29)]          # 25 ... 3200, factor 2^(1/4)
RE_FREE2 = RE_FREE[::2]                                           # factor sqrt(2)
RE_WINDOW = [r for r in RE_FREE2 if 100 <= r <= 1600]
RE_NORM = [10, 14, 20, 28, 40, 55, 80, 110, 150, 200, 250]


def gauss(blobs, sigma=SIG):
    return dict(name="gauss", sigma=sigma, blobs=blobs, images=2, norm="max")


TG = dict(name="tg")
DIP = dict(name="dipole")                      # literal Eqs. (135b)-(136) of [1]: s = pi/2, sigma = pi/5, no images
FAMILY = {  # label -> (class, flow); every shape normalised to unit maximum speed
    "tg": ("J0", dict(name="tg", norm="max")),
    "tg_k2": ("J0", dict(name="tgk", k=2, norm="max")),
    "shear": ("J0", dict(name="kolmo", norm="max")),
    "k5": ("J0", dict(name="k5", norm="max")),
    "monopole": ("J0", gauss([[1, 0.0, 0.0]])),
    "dipole_lit": ("J1", dict(name="dipole", norm="max")),
    "ctr_s2": ("J1", gauss([[1, PI / 2, 0.0], [-1, -PI / 2, 0.0]])),
    "ctr_s38": ("J1", gauss([[1, 3 * PI / 8, 0.0], [-1, -3 * PI / 8, 0.0]])),
    "ctr_s4": ("J1", gauss([[1, PI / 4, 0.0], [-1, -PI / 4, 0.0]])),
    "ctr_s4_thin": ("J1", gauss([[1, PI / 4, 0.0], [-1, -PI / 4, 0.0]], sigma=PI / 8)),
    "co_s2": ("J1", gauss([[1, PI / 2, 0.0], [1, -PI / 2, 0.0]])),
    "co_s4": ("J1", gauss([[1, PI / 4, 0.0], [1, -PI / 4, 0.0]])),
    "mix_025": ("J1", dict(name="mix", a=0.25, norm="max")),
    "mix_05": ("J1", dict(name="mix", a=0.5, norm="max")),
    "mix_1": ("J1", dict(name="mix", a=1.0, norm="max")),
    "rand_1": ("J1", dict(name="rand", seed=1, kmax=3, norm="max")),
    "rand_2": ("J1", dict(name="rand", seed=2, kmax=3, norm="max")),
}
def lamb(s, sigma=PI / 8):
    return dict(name="lamb", sigma=sigma, blobs=[[1, s, 0.0], [-1, -s, 0.0]], norm="max")


EXTRA_FAMILY = {  # added after C_ref was inspected (conventions.md C-10): Gaussian-vorticity (unshielded) pairs
    "lamb_s4": ("J1", lamb(PI / 4)),
    "lamb_s2": ("J1", lamb(PI / 2)),
}
CONTROL_FLOWS = ["tg", "dipole_lit", "ctr_s4", "mix_05"]   # flows of the resolution and Mach series
NREF, UREF = 64, 1.0 / 64


def paper(Re, beta=0.75, u0=1.0, convention="table"):
    return dict(kind="paper", Re=Re, beta=beta, u0=u0, convention=convention)


def free(Re, Nx=NREF, u_ini=UREF):
    return dict(kind="free", Re=Re, Nx=Nx, u_ini=u_ini)


def job(flow, rule):
    spec = dict(flow=flow, rule=rule, Nmax=NMAX)
    jid = hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    return dict(id=jid, **spec)


def groups():
    G = {}
    G["A_repro"] = [job(f, paper(Re)) for f in (TG, DIP) for Re in RE_FIG5]
    G["B_half"] = [job(f, paper(Re, beta=0.5)) for f in (TG, DIP) for Re in RE_HALF]
    G["C_ref"] = [job(f, free(Re)) for _, f in FAMILY.values() for Re in RE_FREE]
    G["C_mach"] = ([job(FAMILY[k][1], free(Re, u_ini=u)) for k in CONTROL_FLOWS for u in (1 / 32, 1 / 128)
                    for Re in RE_FREE2]
                   + [job(FAMILY[k][1], free(Re, u_ini=1 / 256)) for k in ("tg", "dipole_lit") for Re in RE_FREE2])
    G["C_res"] = [job(FAMILY[k][1], free(Re, Nx=n)) for k in CONTROL_FLOWS for n in (32, 48, 96) for Re in RE_FREE2]
    G["C_res128"] = [job(FAMILY[k][1], free(Re, Nx=128)) for k in CONTROL_FLOWS for Re in RE_WINDOW]
    G["B_ext34"] = [job(f, paper(Re)) for f in (TG, DIP) for Re in RE_EXT34 if Re <= 600]
    G["B_ext34hi"] = [job(f, paper(Re)) for f in (TG, DIP) for Re in RE_EXT34 if Re > 600]
    G["E_norm"] = [job(dict(name="dipole", norm=nm), paper(Re)) for nm in ("rms", "max") for Re in RE_NORM]
    G["A_conv"] = [job(f, paper(Re, convention="eq130")) for f in (TG, DIP) for Re in (10, 14, 20, 50, 100, 150)]
    G["A_per"] = [job(dict(name="dipole", images=2), paper(Re)) for Re in (10, 14, 20, 50, 100, 150, 250)]
    G["D_lamb"] = [job(f, free(Re)) for _, f in EXTRA_FAMILY.values() for Re in RE_FREE]
    return G


# run order: cheapest and most informative first; the two most expensive groups last
ORDER = ["A_repro", "A_conv", "A_per", "B_half", "C_ref", "E_norm", "D_lamb", "C_mach", "C_res", "B_ext34", "C_res128", "B_ext34hi"]
