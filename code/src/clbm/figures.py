"""Figures of the report, generated from stored data only. Usage: python -m clbm.figures

All figures are drawn at their printed size (text width 176 mm), so the 8 pt labels are 8 pt on paper (minimum
text size used: 7 pt). Colours: Okabe-Ito palette (colour-blind safe), always doubled by marker or line style.
Outputs are deterministic (fixed metadata, no timestamps).
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import analysis as A
from . import derive as Dv
from . import jobs as J

FIG = os.path.join(A.ROOT, "figures")
W_IN = 176 / 25.4
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2",
          verm="#D55E00", purple="#CC79A7", grey="#777777")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "font.family": "DejaVu Sans", "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                     "pdf.fonttype": 42, "svg.hashsalt": "clbm", "figure.dpi": 100, "savefig.dpi": 300,
                     "mathtext.fontset": "dejavusans"})

LABEL = {"tg": "Taylor–Green (TG)", "tg_k2": "TG, k = 2", "k5": "|k|² = 5 eigenmodes", "monopole": "shielded monopole",
         "shear": "shear sin y", "dipole_lit": "dipole of [1] (literal)", "ctr_s2": "shielded pair, s = π/2",
         "lamb_s2": "Gaussian-ω pair, s = π/2", "co_s2": "like-signed pair, s = π/2", "co_s4": "like-signed pair, s = π/4",
         "ctr_s38": "shielded pair, s = 3π/8", "ctr_s4": "shielded pair, s = π/4", "ctr_s4_thin": "shielded pair, s = π/4, σ = π/8",
         "lamb_s4": "Gaussian-ω pair, s = π/4", "mix_025": "TG + 0.25 TG(k=2)", "mix_05": "TG + 0.5 TG(k=2)",
         "mix_1": "TG + TG(k=2)", "rand_1": "random field, seed 1", "rand_2": "random field, seed 2"}
GROUPS = [("J = 0 (advection term a pure gradient)", ["tg", "tg_k2", "k5", "monopole"], OI["blue"]),
          ("J ≠ 0, vortex pairs that do not translate", ["dipole_lit", "ctr_s2", "lamb_s2", "co_s2", "co_s4"], OI["verm"]),
          ("J ≠ 0, counter-rotating pairs that translate", ["ctr_s38", "ctr_s4", "ctr_s4_thin", "lamb_s4"], OI["green"]),
          ("J ≠ 0, two-scale and random fields", ["mix_025", "mix_05", "mix_1", "rand_1", "rand_2"], OI["purple"])]


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"), metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, metadata={"Software": None})
    plt.close(fig)


def fig1(S):
    """[1] rule, beta = 3/4: eps (Eq. 129 normalisation) vs Re for selected orders, with the markers of [1] Fig. 5."""
    rows = list(csv.DictReader(open(os.path.join(Dv.DER, "fig5_markers.csv"))))
    orders = [(1, OI["blue"], "-"), (2, OI["orange"], "-"), (3, OI["green"], "-"), (5, OI["purple"], "--"), (8, OI["verm"], "-."), (12, OI["black"], ":")]
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.7), sharey=True)
    for ax, key, panel, title in ((axs[0], "paper34/tg", "TG", "(a) Taylor–Green vortex"), (axs[1], "paper34/dipole", "dipole", "(b) Gaussian vortex dipole of [1]")):
        sw = S[key][0]
        Re = np.array([x["p"]["Re"] for x in sw])
        f = np.array([x["p"]["u_ini"] * x["p"]["Re"] ** 0.75 for x in sw])
        eps = np.array([x["r"]["eps_max"] for x in sw]) * f[:, None]
        for n, col, ls in orders:
            ax.plot(Re, eps[:, n - 1], color=col, ls=ls, label=f"$N_C$ = {n}", zorder=3)
        for nc, mk in ((1, "D"), (2, "D"), (3, "^")):
            r = [(float(q["Re_plot"]), float(q["eps_centroid"])) for q in rows if q["panel"] == panel and int(q["NC"]) == nc]
            ax.plot([a for a, _ in r], [b for _, b in r], ls="none", marker=mk, ms=3.2, mfc="none", mec="k", mew=0.5, zorder=4,
                    label="markers of [1], Fig. 5" if nc == 1 else None)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-5, 3); ax.set_xlim(9, 1100)
        ax.set_xlabel("Reynolds number Re"); ax.set_title(title, loc="left")
        ax.grid(True, which="major", lw=0.3, color="#cccccc")
    axs[0].set_ylabel(r"truncation error $\varepsilon_C$ (Eq. 129 norm.)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, frameon=False, handlelength=2.0, columnspacing=1.0, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.92))
    save(fig, "fig1_reproduction")


def _bar(ax, y, c, color, marker, xmax, dy=0.0, lw=2.2):
    if c["kind"] == "crossing":
        lo, hi = c["first"][0], c["first"][1]
        ax.plot([lo, hi], [y + dy, y + dy], color=color, lw=lw, solid_capstyle="butt", zorder=3)
        ax.plot([np.sqrt(lo * hi)], [y + dy], marker=marker, ms=3.6, color=color, mec="k", mew=0.3, zorder=4)
    elif c["kind"] == "bound_above":
        ax.annotate("", xy=(xmax * 1.32, y + dy), xytext=(xmax * 1.02, y + dy), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0), zorder=4)


def fig2(TH):
    """(a) Threshold chart for all flows on the reference grid. (b) Tail slope versus Re for all flows."""
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 3.45), gridspec_kw=dict(width_ratios=[1.45, 1.0]))
    ax = axs[0]
    y, yt, yl = 0, [], []
    tails = []
    for gname, keys, col in GROUPS:
        for k in keys:
            t = TH[f"ref/{k}"]["eps_max"]
            _bar(ax, y, t["T12"], OI["black"], "s", 3200, dy=-0.22)
            _bar(ax, y, t["T_gamma5"], OI["orange"], "o", 3200, dy=0.0)
            _bar(ax, y, t["T_tail"], OI["sky"], "D", 3200, dy=0.22)
            if t["T_tail"]["kind"] == "crossing":
                tails += list(t["T_tail"]["first"][:2])
            yt.append(y); yl.append(LABEL[k]); y += 1
        ax.axhline(y - 0.5, color="#999999", lw=0.4)
    ax.axvspan(min(tails), max(tails), color=OI["sky"], alpha=0.18, lw=0, zorder=1)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7); ax.set_ylim(y - 0.5, -0.5)
    ax.set_xscale("log"); ax.set_xlim(60, 3200 * 1.4); ax.set_xlabel("Reynolds number Re")
    ax.axvline(3200, color="k", lw=0.5, ls=":")
    ax.set_title("(a) thresholds, reference grid", loc="left")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=OI["black"], lw=2.2, marker="s", ms=3.6, label=r"$T_{12}$ (criterion of [1])"),
         Line2D([], [], color=OI["orange"], lw=2.2, marker="o", ms=3.6, label=r"$T_\Gamma(5)$"),
         Line2D([], [], color=OI["sky"], lw=2.2, marker="D", ms=3.6, label=r"$T_{\rm tail}$"),
         Line2D([], [], color="k", lw=1.0, marker=">", ms=3.5, label="no crossing up to 3200")]
    ax.legend(handles=h, loc="lower right", frameon=True, framealpha=0.95, edgecolor="none", borderaxespad=0.3, handlelength=1.8)
    ax = axs[1]
    for gi, (gname, keys, col) in enumerate(GROUPS):
        for i, k in enumerate(keys):
            t = TH[f"ref/{k}"]["eps_max"]
            ax.plot(t["Re"], t["gamma_tail"], color=col, lw=0.9, ls=["-", "--", "-.", ":"][gi], label=["J = 0", "pairs, no translation", "pairs, translating", "two-scale / random"][gi] if i == 0 else None)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvspan(min(tails), max(tails), color=OI["sky"], alpha=0.18, lw=0)
    ax.set_xscale("log"); ax.set_xlim(25, 3200); ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel("Reynolds number Re"); ax.set_ylabel(r"tail slope $\Gamma_{\rm tail}$ of ln $\varepsilon_N$, $N$ = 8…12")
    ax.set_title("(b) growth of the high-order error", loc="left")
    ax.legend(loc="lower right", frameon=False, borderaxespad=0.3, handlelength=2.4)
    ax.grid(True, which="major", lw=0.3, color="#cccccc")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    save(fig, "fig2_family")


def fig3(S, D):
    """(a) eps_N versus N at Re = 400 for representative flows. (b), (c) Mach scaling at fixed Re and N_x."""
    fig, axs = plt.subplots(1, 3, figsize=(W_IN, 2.75), gridspec_kw=dict(width_ratios=[1.3, 1.0, 1.0]))
    ax = axs[0]
    sel = [("tg", OI["blue"], "o", "-"), ("monopole", OI["sky"], "s", "-"), ("dipole_lit", OI["verm"], "D", "-"), ("lamb_s4", OI["green"], "^", "--"),
           ("ctr_s4", OI["orange"], "v", "--"), ("mix_05", OI["purple"], "P", ":"), ("rand_1", OI["black"], "X", ":")]
    N = np.arange(1, 13)
    for k, col, mk, ls in sel:
        x = [y for y in S[f"ref/{k}"][0] if y["p"]["Re"] == 400][0]
        ax.plot(N, x["r"]["eps_max"], color=col, marker=mk, ms=3, ls=ls, lw=0.9, label=LABEL[k].replace(" (literal)", "").replace("Taylor–Green (TG)", "Taylor–Green"))
    ax.set_yscale("log"); ax.set_xticks([1, 2, 4, 6, 8, 10, 12]); ax.set_xlabel("truncation order $N_C$"); ax.set_ylabel(r"$\varepsilon_C$ at Re = 400")
    ax.set_title("(a) error versus order", loc="left"); ax.set_ylim(1e-5, 1e10)
    ax.legend(loc="upper left", frameon=False, fontsize=7, ncol=1, handlelength=2.2, borderaxespad=0.2, labelspacing=0.2)
    ax.grid(True, which="major", lw=0.3, color="#cccccc")
    for ax, k, title in ((axs[1], "tg", "(b) Taylor–Green, Re = 800"), (axs[2], "dipole_lit", "(c) dipole of [1], Re = 800")):
        sc = [s for s in D["mach_scaling"][k] if s["Re"] == 800][0]
        u = np.array(sc["u"]); E = np.array(sc["eps"])
        for i, (n, col, mk) in enumerate(zip(sc["orders"], (OI["blue"], OI["orange"], OI["green"], OI["verm"]), "osD^")):
            ax.plot(u, E[:, i], color=col, marker=mk, ms=3.2, label=f"$N_C$ = {n}: slope {sc['slopes'][i]:.2f}")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(u); ax.set_xticklabels([f"1/{round(1 / v)}" for v in u]); ax.minorticks_off(); ax.set_yscale("log")
        ax.set_xlabel(r"initial lattice velocity $u_{\rm ini}$"); ax.set_title(title, loc="left")
        ax.grid(True, which="major", lw=0.3, color="#cccccc")
        ax.set_ylim(E.min() / 3, E.max() * 3e4)
        ax.legend(loc="upper left", frameon=False, fontsize=7, borderaxespad=0.2, labelspacing=0.2, handlelength=1.6)
    axs[1].set_ylabel(r"$\varepsilon_C$")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    save(fig, "fig3_mechanism")


def main(allow_incomplete=False):
    recs = A.load_all()
    S = Dv.named_sweeps(recs)
    TH = json.load(open(os.path.join(Dv.DER, "thresholds.json")))
    D = json.load(open(os.path.join(Dv.DER, "derived.json")))
    fig1(S); fig2(TH); fig3(S, D)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
