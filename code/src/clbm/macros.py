"""Derived data -> LaTeX number macros and generated tables (report/generated/). No number in the report is typed by hand.

Usage: python -m clbm.macros [--allow-incomplete]
Conventions: upper bounds are rounded up (fmt_up), lower bounds down (fmt_dn); brackets are on-grid values.
"""
import json
import math
import os
import sys

import numpy as np

from . import analysis as A
from . import derive as Dv
from . import jobs as J

GEN = os.path.join(A.ROOT, "report", "generated")
AGG_LABEL = {"eps_max": "max over $t$ (ref)", "eps_end": "final time", "eps_mean": "time mean", "eps_late": "max, second half",
             "epsrel_max": "rel. to current speed", "epsrms_max": "r.m.s. over sites"}


# ------------------------------------------------------------------------------------------------ formatting
def g(x):
    return f"{x:g}"


def sci(x, sig=2, mode="near"):
    """a x 10^b in math mode, mantissa with `sig` significant digits; mode 'up'/'dn' rounds the mantissa outward."""
    if x == 0:
        return "$0$"
    b = math.floor(math.log10(abs(x)))
    a = x / 10 ** b
    q = 10 ** (sig - 1)
    a = {"near": round(a * q) / q, "up": math.ceil(a * q - 1e-9) / q, "dn": math.floor(a * q + 1e-9) / q}[mode]
    if a >= 10:
        a /= 10; b += 1
    return f"${a:.{sig - 1}f}\\times10^{{{b}}}$"


def fix(x, nd=2, mode="near"):
    q = 10 ** nd
    v = {"near": round(x * q) / q, "up": math.ceil(x * q - 1e-9) / q, "dn": math.floor(x * q + 1e-9) / q}[mode]
    return f"{v:.{nd}f}"


def br(c, with_pair=False):
    """Text form of a classified threshold: '(lo, hi]', '> X', '< X' or 'n/a' (+ superscript m if marginal)."""
    kind = c["kind"]
    if kind == "crossing":
        f = c["first"] if "first" in c else c["bracket"]
        s = f"({g(f[0])}, {g(f[1])}]" if f[0] is not None else f"< {g(f[1])}"
        if c.get("marginal"):
            s += "\\textsuperscript{m}"
    elif kind == "bound_above":
        s = f"> {g(c['x_max'])}"
        if c.get("marginal"):
            s += "\\textsuperscript{m}"
    elif kind == "below_range":
        s = f"< {g(c['x_min'])}"
    else:
        s = "n/a"
    if with_pair and c.get("pair") and kind == "crossing":
        s += f" p{c['pair']}"
    return s


def interp_txt(c):
    return g(float(f"{c['first'][2]:.3g}"))


def same_brackets(cs):
    keys = {(c["kind"], tuple(c["first"][:2]) if c["kind"] == "crossing" else c.get("x_max")) for c in cs}
    return len(keys) == 1


# ------------------------------------------------------------------------------------------------ tables
def tabular(spec, header, rows):
    out = ["\\begin{tabular}{%s}" % spec, "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def tab_paper(TH):
    cols = [("paper34/tg", "TG, $\\beta=3/4$"), ("paper34/dipole", "dipole, $\\beta=3/4$"), ("paper12/tg", "TG, $\\beta=1/2$"), ("paper12/dipole", "dipole, $\\beta=1/2$")]
    defs = [("T12", "$T_{12}$ (criterion of [1])"), ("T_first5", "$T_{\\mathrm{first}}(5)$"), ("T_gamma5", "$T_\\Gamma(5)$"),
            ("T_all5", "$T_{\\mathrm{all}}(5)$"), ("T_tail", "$T_{\\mathrm{tail}}$ ($N_C=8$--$12$)")]
    rows = [[lab] + [br(TH[k]["eps_max"][key], with_pair=True) for k, _ in cols] for key, lab in defs]
    return tabular("lcccc", ["Definition"] + [c for _, c in cols], rows)


SENS_FLOWS = [("tg", "TG"), ("dipole_lit", "dipole of [1]"), ("ctr_s4", "shielded pair, $s=\\pi/4$"), ("mix_05", "TG + 0.5 TG($k$=2)")]
SHORT = {"eps_end": "final time", "eps_mean": "time mean", "eps_late": "second half", "epsrel_max": "relative", "epsrms_max": "r.m.s."}


def sens_variations(TH, k):
    """label -> thresholds dict for every variation of control flow k (reference excluded)."""
    V = {}
    for n in (32, 48, 96):
        if f"res/{k}/{n}" in TH:
            V[f"$N_x$={n}"] = TH[f"res/{k}/{n}"]["eps_max"]
    for u in (32, 128, 256):
        if f"mach/{k}/{u}" in TH:
            V[f"$u_{{\\mathrm{{ini}}}}$=1/{u}"] = TH[f"mach/{k}/{u}"]["eps_max"]
    for agg in A.AGGS[1:]:
        V[SHORT[agg]] = TH[f"mach/{k}/64"][agg]
    return V


def tab_sens(TH):
    """Compact: reference bracket, number of variations that leave it unchanged, and every deviating entry."""
    rows = []
    for k, lab in SENS_FLOWS:
        ref = TH[f"mach/{k}/64"]["eps_max"]; V = sens_variations(TH, k)
        r = [lab]
        for name in ("T12", "T_tail"):
            dev = [(l, t[name]) for l, t in V.items() if not same_brackets([ref[name], t[name]])]
            r += [br(ref[name]), f"{len(V) - len(dev)} of {len(V)}", "; ".join(f"{br(c)} {l}" for l, c in dev) if dev else "none"]
        rows.append(r)
    head = ["Flow", "$T_{12}$, ref", "same", "other values", "$T_{\\mathrm{tail}}$, ref", "same", "other values"]
    return tabular("lccp{3.3cm}ccp{2.9cm}", head, rows)


def tab_sensfull(TH):
    rows = []
    def row(label, keyfun, agg="eps_max"):
        r = [label]
        for k, _ in SENS_FLOWS:
            key = keyfun(k)
            if key in TH:
                t = TH[key][agg]; r += [br(t["T12"]), br(t["T_tail"])]
            else:
                r += ["--", "--"]
        rows.append(r)
    row("ref", lambda k: f"mach/{k}/64")
    for n in (32, 48, 96):
        row(f"$N_x={n}$", lambda k, n=n: f"res/{k}/{n}")
    for n in (64, 96, 128):
        row(f"$N_x={n}$, window", lambda k, n=n: f"resw/{k}/{n}")
    for u in (32, 128, 256):
        row(f"$u_{{\\mathrm{{ini}}}}=1/{u}$", lambda k, u=u: f"mach/{k}/{u}")
    for agg in A.AGGS[1:]:
        row(AGG_LABEL[agg], lambda k: f"mach/{k}/64", agg)
    head = ["Variation"] + [x for _, lab in SENS_FLOWS for x in (f"{lab}: $T_{{12}}$", "$T_{\\mathrm{tail}}$")]
    return tabular("l" + "cc" * len(SENS_FLOWS), head, rows)


def tab_family(TH, D):
    from .figures import GROUPS, LABEL
    rows = []
    prem = D["premise"]
    for gname, keys, _ in GROUPS + [("", ["shear"], None)]:
        for k in keys:
            t = TH[f"ref/{k}"]["eps_max"]; d = D["descriptors"][k]
            if k in prem:
                v = [x["disp_end_sigma"] for x in prem[k] if x["Re"] >= 100]
                disp = f"{fix(min(v), 2)}--{fix(max(v), 2)}"
            else:
                disp = "--"
            cls = dict(J.FAMILY, **J.EXTRA_FAMILY)[k][0]
            rows.append([LABEL[k].replace("|k|²", "$|k|^2$").replace("π", "$\\pi$").replace("σ", "$\\sigma$").replace("ω", "$\\omega$").replace("≠", "$\\neq$").replace("²", "$^2$").replace("–", "--"),
                         "$J=0$" if cls == "J0" else "$J\\neq0$", sci(d["chi_AV"], 2) if d["chi_AV"] > 1e-9 else "0", fix(d["chi_rms"], 2), disp,
                         br(t["T12"]), br(t["T_first5"], True), br(t["T_gamma5"]), br(t["T_all5"], True), br(t["T_tail"]), str(t["n_opt"][-1])])
    head = ["Flow", "Class", "$\\chi$", "$u_{\\mathrm{rms}}/u_{\\max}$", "core disp./$\\sigma$", "$T_{12}$", "$T_{\\mathrm{first}}(5)$", "$T_\\Gamma(5)$", "$T_{\\mathrm{all}}(5)$", "$T_{\\mathrm{tail}}$", "$N_{\\mathrm{opt}}$"]
    return tabular("llccccccccc", head, rows)


def tab_pairs(TH):
    cols = [("paper34/tg", "TG, $\\beta=3/4$"), ("paper34/dipole", "dipole, $\\beta=3/4$"), ("paper12/tg", "TG, $\\beta=1/2$"), ("paper12/dipole", "dipole, $\\beta=1/2$"),
            ("ref/tg", "TG, ref. grid"), ("ref/dipole_lit", "dipole, ref. grid")]
    rows = []
    for n in range(1, 12):
        r = [f"{n} $\\to$ {n + 1}"]
        for k, _ in cols:
            c = TH[k]["eps_max"]["pairs"][str(n)]
            s = br(c)
            if c["kind"] == "crossing" and c["persistent"] is None:
                s += "\\textsuperscript{*}"
            elif c["kind"] == "crossing" and c["persistent"][:2] != c["first"][:2]:
                s += f"; ({g(c['persistent'][0])}, {g(c['persistent'][1])}]"
            r.append(s)
        rows.append(r)
    return tabular("lcccccc", ["Pair"] + [c for _, c in cols], rows)


def tab_agg(TH):
    cols = [("paper34/tg", "TG, $\\beta=3/4$"), ("paper34/dipole", "dipole, $\\beta=3/4$"), ("paper12/tg", "TG, $\\beta=1/2$"), ("paper12/dipole", "dipole, $\\beta=1/2$")]
    rows = []
    for agg in A.AGGS:
        for key, lab in (("T12", "$T_{12}$"), ("T_first5", "$T_{\\mathrm{first}}(5)$"), ("T_gamma5", "$T_\\Gamma(5)$"), ("T_tail", "$T_{\\mathrm{tail}}$")):
            rows.append([AGG_LABEL[agg] if key == "T12" else "", lab] + [br(TH[k][agg][key], True) for k, _ in cols])
    return tabular("llcccc", ["Aggregation", "Threshold"] + [c for _, c in cols], rows)


def tab_checks():
    C = json.load(open(os.path.join(Dv.DER, "carleman_checks.json")))
    rows = []
    for k in sorted(C):
        parts = k.split()
        rows.append([parts[0].replace("x", "$\\times$"), parts[1].split("=")[1], parts[2].split("=")[1], parts[3].split("=")[1],
                     sci(C[k]["agreement"], 1, "up"), sci(C[k]["detectable_truncation_error"], 2, "dn")])
    return tabular("lccccc", ["Lattice", "$\\tau$", "$N_C$", "steps", "max |series $-$ explicit|", "truncation error of the case"], rows), C


def tab_faults():
    F = json.load(open(os.path.join(Dv.DER, "fault_injection.json")))
    rows = [[r["fault"].replace("_", "\\_").replace("->", "$\\to$"), r.get("file", "--").replace("_", "\\_"), "fails" if r["run_tests_exit"] else "passes", "fails" if r["pytest_exit"] else "passes"] for r in F["results"]]
    return tabular("llcc", ["Injected fault", "File", "run\\_tests.py", "pytest"], rows), F


def tab_fig5(D):
    import csv
    rows = list(csv.DictReader(open(os.path.join(Dv.DER, "fig5_comparison.csv"))))
    out = []
    for panel in ("TG", "dipole"):
        for nc in (1, 2, 3):
            r = np.array([float(x["ratio_ours_over_paper_centroid"]) for x in rows if x["panel"] == panel and int(x["NC"]) == nc])
            b = np.array([float(x["ratio_ours_over_paper_bbox"]) for x in rows if x["panel"] == panel and int(x["NC"]) == nc])
            out.append([panel if panel == "TG" else "dipole", str(nc), str(len(r)), fix(r.min(), 4, "dn"), fix(r.max(), 4, "up"),
                        (fix(b.min(), 4, "dn") + "--" + fix(b.max(), 4, "up")) if nc == 3 else "same"])
    return tabular("lccccc", ["Panel", "$N_C$", "markers", "min ours/paper", "max ours/paper", "with bounding-box anchor"], out)


def tab_inventory(recs):
    G = J.groups()
    desc = {"A_repro": "TG and dipole of [1], rule (3), $\\beta=3/4$, the Re values of [1] Fig.~5",
            "A_conv": "same with $u_{\\mathrm{ini}}$ of Eq.~(130b)", "A_per": "periodised dipole, rule (3)",
            "B_half": "TG and dipole, rule (3), $\\beta=1/2$", "B_ext34": "TG and dipole, rule (3), $\\beta=3/4$, extension to Re = 600",
            "B_ext34hi": "same, Re = 700 to 1000", "C_res128": "resolution series, $N_x=128$, Re window",
            "C_ref": "17 registered flows, reference grid", "D_lamb": "2 Gaussian-vorticity pairs, reference grid",
            "C_mach": "Mach series, 4 flows", "C_res": "resolution series, 4 flows", "E_norm": "dipole with r.m.s. and maximum normalisation, rule (3)"}
    by = {r["id"]: r for r in recs}
    rows = []
    for gname in J.ORDER:
        rs = [by[j["id"]] for j in G[gname] if j["id"] in by]
        if not rs:
            continue
        rows.append([gname.replace("_", "\\_"), desc[gname], str(len(G[gname])), f"{g(min(r['p']['Re'] for r in rs))}--{g(max(r['p']['Re'] for r in rs))}",
                     f"{min(r['p']['Nx'] for r in rs)}--{max(r['p']['Nx'] for r in rs)}", fix(sum(r["meta"]["elapsed_s"] for r in rs) / 3600, 2)])
    return tabular("llcccc", ["Group", "Content", "runs", "Re", "$N_x$", "CPU h"], rows)


# ------------------------------------------------------------------------------------------------ predictions
def predictions(D, TH, S):
    P = []
    fam = J.FAMILY
    prem = D["premise"]
    sym = max(x["disp_end_sigma"] for x in prem["ctr_s2"])
    c4 = [x["disp_end_sigma"] for x in prem["ctr_s4"] if x["Re"] >= 100]
    P.append(("P1", "the $s=\\pi/2$ pair does not translate (< 0.05$\\sigma$); the $s=\\pi/4$ pair moves > $\\sigma$ at every $\\mathrm{Re}\\ge100$",
              "partly" if sym < 0.05 and min(c4) <= 1 else ("held" if sym < 0.05 else "failed"),
              f"first half held (displacement below {sci(max(sym, 1e-12), 1, 'up')}$\\sigma$); second half failed at the lowest Re (range {fix(min(c4), 2, 'dn')}--{fix(max(c4), 2, 'up')}$\\sigma$)" if min(c4) <= 1 else "both halves held"))
    tgp = D["tg_premise"]
    ms = D["mach_scaling"]["tg"]
    sl_r = [m["slope_residual"] for m in ms if "slope_residual" in m]
    ok2 = tgp["r_max_min"] > 1e-3 and all(0.75 <= s <= 1.25 for s in sl_r)
    P.append(("P2", "TG is not purely decaying in the LBE: shape residual > $10^{-3}$, proportional to $u_{\\mathrm{ini}}$ (log-slope $1\\pm0.25$)",
              "held" if ok2 else "failed", f"residual {sci(tgp['r_max_min'], 2, 'dn')}--{sci(tgp['r_max_max'], 2, 'up')}; slopes {fix(min(sl_r), 2)}--{fix(max(sl_r), 2)}"))
    j0 = [k for k in fam if fam[k][0] == "J0"]; j1 = [k for k in fam if fam[k][0] == "J1"]
    j0_cross = [k for k in j0 if TH[f"ref/{k}"]["eps_max"]["T12"]["kind"] == "crossing"]
    j1_none = [k for k in j1 if TH[f"ref/{k}"]["eps_max"]["T12"]["kind"] != "crossing"]
    P.append(("P3", "no $J=0$ flow has a $T_{12}$ crossing up to 3200; every $J\\neq0$ flow has one",
              "partly" if not j0_cross and j1_none else ("held" if not j0_cross else "failed"),
              f"first half held; second half failed for {len(j1_none)} of {len(j1)} registered $J\\neq0$ flows"))
    tg, dp = D["mach_scaling"]["tg"], D["mach_scaling"]["dipole_lit"]
    s1 = [m["slopes"][0] for m in tg]
    rho_falls = all(all(np.diff(np.array(m["eps"])[:, 1] / np.array(m["eps"])[:, 0]) < 0) for m in tg)   # u decreasing along the list
    dchg = max(max(m["max_change_per_halving"][0], abs(_rho_change(m))) for m in dp)
    ok4 = all(0.75 <= s <= 1.25 for s in s1) and rho_falls and dchg < 0.2
    P.append(("P4", "TG: $\\varepsilon_C(1)\\propto u_{\\mathrm{ini}}$ and $\\rho_1$ falls with $u_{\\mathrm{ini}}$; dipole ($\\mathrm{Re}\\ge200$): $\\varepsilon_C(1)$, $\\rho_1$ change < 20 \\% per halving",
              "held" if ok4 else "failed", f"TG slopes {fix(min(s1), 2)}--{fix(max(s1), 2)}; dipole largest change {fix(100 * dchg, 1, 'up')} \\%"))
    chtg = all(x["comp1"] > x["sol1"] for x in D["character"]["tg"])
    chdp = all(x["sol1"] > x["comp1"] for x in D["character"]["dipole_lit"] if x["Re"] >= 100)
    P.append(("P5", "at $N_C=1$ the compressible part dominates TG's error and the solenoidal part the dipole's ($\\mathrm{Re}\\ge100$)",
              "held" if chtg and chdp else "failed", "true at every Re of the reference grid" if chtg and chdp else "see Appendix E"))
    st = D["descriptor_stats"]["T12"]
    rank_ok = st["chi_AV"]["spearman"] <= -0.7
    coll_ok = st["chi_AV"]["spread_scaled"] <= 0.5 * st["spread_raw"]
    P.append(("P6", "$T_{12}$ falls as $\\chi$ rises (Spearman coefficient at most $-0.7$) and the spread of $T_{12}\\chi$ is at most half that of $T_{12}$",
              "held" if rank_ok and coll_ok else ("partly" if rank_ok or coll_ok else "failed"),
              f"Spearman {fix(st['chi_AV']['spearman'], 2)} over {st['n_with_crossing']} flows; spread {fix(st['chi_AV']['spread_scaled'], 1)} against {fix(st['spread_raw'], 1)}; {len(st['without'])} flows without crossing not predicted"))
    reg_tail = {k: TH[f"ref/{k}"]["eps_max"]["T_tail"] for k in fam}
    n_cross = sum(1 for c in reg_tail.values() if c["kind"] == "crossing")
    P.append(("P7a", "every one of the 17 registered flows has a $T_{\\mathrm{tail}}$ crossing; largest/smallest bracket midpoint < 3",
              "held" if n_cross == 17 and D["tail"]["spread"] < 3 else ("partly" if D["tail"]["spread"] < 3 else "failed"),
              f"{n_cross} of 17 (the shear flow has no measurable error); ratio {fix(D['tail']['spread'], 2, 'up')}"))
    s8 = [m["slopes"][3] for m in tg]
    gsp = max(_growth_change(m) for m in tg)
    d8 = max(m["max_change_per_halving"][3] for m in dp)
    P.append(("P7b", "TG above $T_{\\mathrm{tail}}$: $\\varepsilon_C(8)\\propto u_{\\mathrm{ini}}^p$, $p\\ge1.5$, growth factor changes < 20 \\% per halving; dipole: $\\varepsilon_C(8)$ changes < 20 \\%",
              "held" if min(s8) >= 1.5 and gsp < 0.2 and d8 < 0.2 else "failed",
              f"$p$ = {fix(min(s8), 2)}--{fix(max(s8), 2)}; growth factor change {fix(100 * gsp, 1, 'up')} \\%; dipole {fix(100 * d8, 1, 'up')} \\%"))
    nopt = {k: TH[f"ref/{k}"]["eps_max"]["n_opt"][-1] for k in fam if k != "shear"}   # shear: no measurable error
    ok7c = min(nopt[k] for k in j0 if k in nopt) > max(nopt[k] for k in j1)
    P.append(("P7c", "at Re = 3200 the best order is larger for every $J=0$ flow than for every $J\\neq0$ flow", "held" if ok7c else "failed",
              f"$J=0$: {min(nopt[k] for k in j0 if k in nopt)}--{max(nopt[k] for k in j0 if k in nopt)}; $J\\neq0$: {min(nopt[k] for k in j1)}--{max(nopt[k] for k in j1)}"))
    lam = {k: TH[f"ref/{k}"]["eps_max"]["T_tail"] for k in J.EXTRA_FAMILY}
    lo, hi = D["tail"]["min"] / 1.5, D["tail"]["max"] * 1.5
    in_rng = all(c["kind"] == "crossing" and lo <= Dv.mid(c) <= hi for c in lam.values())
    l4 = [x["disp_end_sigma"] for x in prem["lamb_s4"] if x["Re"] >= 100]
    P.append(("P8", "both Gaussian-vorticity pairs have $T_{\\mathrm{tail}}$ within the range of the other flows widened by 1.5; the $s=\\pi/4$ pair moves > 2$\\sigma_\\omega$ at $\\mathrm{Re}\\ge100$",
              "held" if in_rng and min(l4) > 2 else ("partly" if in_rng or min(l4) > 2 else "failed"),
              f"$T_{{\\mathrm{{tail}}}}$: {', '.join(br(c) for c in lam.values())}; displacement {fix(min(l4), 2, 'dn')}--{fix(max(l4), 2, 'up')}$\\sigma_\\omega$"))
    return P


def _rho_change(m):
    E = np.array(m["eps"]); rho = E[:, 1] / E[:, 0]
    return float(np.max(np.abs(rho[1:] / rho[:-1] - 1)))


def _growth_change(m):
    gch = np.array(m["growth"])
    return float(np.max(np.abs(gch[1:] / gch[:-1] - 1)))


# ------------------------------------------------------------------------------------------------ main
def main(allow_incomplete=False):
    D, TH, S = Dv.main(allow_incomplete)
    recs = A.load_all()
    os.makedirs(GEN, exist_ok=True)
    M = {}
    T = lambda key, name, agg="eps_max": TH[key][agg][name]
    inv = D["inventory"]
    # design constants (from jobs.py)
    M["NmaxOrder"] = str(J.NMAX); M["NRefGrid"] = str(J.NREF); M["NReFree"] = str(len(J.RE_FREE))
    M["ReFreeMin"] = g(J.RE_FREE[0]); M["ReFreeMax"] = g(J.RE_FREE[-1])
    M["ReWinMin"] = g(J.RE_WINDOW[0]); M["ReWinMax"] = g(J.RE_WINDOW[-1])
    M["NFlowsTotal"] = str(len(Dv.FAM)); M["MarginalRatio"] = g(A.MARGINAL_RATIO); M["EpsFloor"] = sci(A.EPS_FLOOR, 1)
    M["ReExtMax"] = g(max(J.RE_EXT34)); M["ReHalfMin"] = g(min(J.RE_HALF)); M["ReHalfMax"] = g(max(J.RE_HALF))
    M["NReA"] = str(len(J.RE_FIG5) + len(J.RE_EXT34)); M["NReB"] = str(len(J.RE_HALF))
    M["ReShow"] = "400"; M["ReMach"] = "800"
    # inventory / verification
    M["NJobs"] = str(inv["n_jobs_defined"]); M["CpuHours"] = fix(inv["cpu_hours"], 1)
    M["GnormMax"] = fix(inv["gnorm_max"], 2, "up"); M["GnormMaxPaper"] = fix(inv["gnorm_max_paper"], 2, "up")
    M["ConsDriftUp"] = sci(inv["conservation_drift_max"], 1, "up")
    M["ReMaxAll"] = g(inv["Re_max"]); M["NxMaxAll"] = "$%d^2$" % inv["Nx_max"]
    ts = json.load(open(os.path.join(Dv.DER, "test_summary.json")))
    M["NTests"] = str(ts["passed"])
    tabc, C = tab_checks()
    M["NCarlCases"] = str(len(C)); M["CarlAgreeUp"] = sci(max(v["agreement"] for v in C.values()), 1, "up")
    M["CarlTruncMin"] = sci(min(v["detectable_truncation_error"] for v in C.values()), 1, "dn")
    M["CarlNCmax"] = str(max(int(k.split("NC=")[1].split()[0]) for k in C))
    M["CarlOrders"] = str(int(math.floor(math.log10(min(v["detectable_truncation_error"] / max(v["agreement"], 1e-300) for v in C.values())))))
    tabf, F = tab_faults()
    M["NFaults"] = str(F["n_faults"]); M["NFaultsDetected"] = str(F["n_detected"])
    val = json.load(open(os.path.join(Dv.DER, "validation.json")))
    M["TGDecayErr"] = sci(val["tg_decay_rel_err"]["64"], 1, "up")
    # reproduction
    f5 = D["fig5"]
    M["NMarkers"] = str(f5["n_markers"]); M["ReproDevUp"] = sci(f5["max_abs_dev"], 1, "up")
    M["ReproRatioMin"] = fix(f5["ratio_min"], 4, "dn"); M["ReproRatioMax"] = fix(f5["ratio_max"], 4, "up")
    M["ReproReMin"] = g(f5["re_min"]); M["ReproReMax"] = g(f5["re_max"])
    cv = D["conventions"]
    M["EqOneThirtyMax"] = fix(max(cv["eq130_tg"]["ratio_max"], cv["eq130_dipole"]["ratio_max"]), 2)
    M["PerDipMax"] = fix(cv["periodised_dipole"]["ratio_max"], 2)
    M["TriBboxRatio"] = fix(0.5 * (f5["tri_bbox_ratio_min"] + f5["tri_bbox_ratio_max"]), 3)
    M["DipJump"] = fix(100 * val["dipole_jump_rel"], 0) + " \\%"
    # [1]-rule thresholds
    M["TGTwelveReMaxA"] = g(T("paper34/tg", "T12")["x_max"]) if T("paper34/tg", "T12")["kind"] == "bound_above" else "??"
    M["TGTwelveReMaxB"] = g(T("paper12/tg", "T12")["x_max"]) if T("paper12/tg", "T12")["kind"] == "bound_above" else "??"
    M["DipTwelveA"] = br(T("paper34/dipole", "T12")); M["DipTwelveB"] = br(T("paper12/dipole", "T12"))
    M["TGFirstA"] = br(T("paper34/tg", "T_first5")); M["TGFirstB"] = br(T("paper12/tg", "T_first5"))
    M["TGFirstPairA"] = str(T("paper34/tg", "T_first5").get("pair", "?"))
    M["DipFirstA"] = br(T("paper34/dipole", "T_first5")); M["DipFirstB"] = br(T("paper12/dipole", "T_first5"))
    M["DipAllA"] = br(T("paper34/dipole", "T_all5")); M["DipAllB"] = br(T("paper12/dipole", "T_all5"))
    lows = [T(k, "T_first5")["bracket"][i] for k in ("paper34/tg", "paper34/dipole", "paper12/tg", "paper12/dipole") for i in (0, 1) if T(k, "T_first5")["kind"] == "crossing"]
    M["BandLowRange"] = f"{g(min(lows))}--{g(max(lows))}"
    sw = S["paper34/tg"][0]
    M["TGRiseLevel"] = sci(max(x["r"]["eps_max"][4] for x in sw if x["p"]["Re"] <= f5["re_max"]), 1, "up")
    # premise
    prem = D["premise"]
    M["DispSymUp"] = sci(max(max(x["disp_max_sigma"] for x in prem["ctr_s2"]), 1e-12), 1, "up")
    M["DispLitMax"] = fix(max(x["disp_max_sigma"] for x in prem["dipole_lit"]), 2, "up")
    M["DispReMin"] = "100"
    c4 = [x["disp_end_sigma"] for x in prem["ctr_s4"] if x["Re"] >= 100]
    l4 = [x["disp_end_sigma"] for x in prem["lamb_s4"] if x["Re"] >= 100]
    M["DispCtrRange"] = f"{fix(min(c4), 2, 'dn')}--{fix(max(c4), 2, 'up')}"; M["DispLambRange"] = f"{fix(min(l4), 2, 'dn')}--{fix(max(l4), 2, 'up')}"
    tgp = D["tg_premise"]
    M["TGrRange"] = f"{fix(100 * tgp['r_max_min'], 1, 'dn')}--{fix(100 * tgp['r_max_max'], 1, 'up')} \\%"
    # family
    t12 = D["t12"]; tail = D["tail"]
    crossing = [k for k in Dv.FAM if T(f"ref/{k}", "T12")["kind"] == "crossing"]
    none = [k for k in Dv.FAM if T(f"ref/{k}", "T12")["kind"] == "bound_above"]
    M["TtwelveNCross"] = str(len(crossing)); M["TtwelveNNone"] = str(len(none))
    ti = [Dv.interp(T(f"ref/{k}", "T12")) for k in crossing]
    M["TtwelveMin"] = g(float(f"{min(ti):.2g}")); M["TtwelveMax"] = g(float(f"{max(ti):.2g}"))
    trans = ["ctr_s38", "ctr_s4", "ctr_s4_thin", "lamb_s4"]
    M["NTransNoCross"] = str(sum(1 for k in trans if k in none)); M["NTrans"] = str(len(trans))
    M["LambTwelve"] = br(T("ref/lamb_s4", "T12"))
    e1 = [S[f"ref/{k}"][0][-1]["r"]["eps_max"][0] for k in trans]
    M["TransEpsOneMin"] = fix(min(e1), 2, "dn"); M["TransEpsOneMax"] = fix(max(e1), 2, "up")
    M["ShearEps"] = sci(max(S["ref/shear"][0][-1]["r"]["eps_max"]), 1, "up")
    tails = {k: T(f"ref/{k}", "T_tail") for k in Dv.FAM}
    tcross = {k: c for k, c in tails.items() if c["kind"] == "crossing"}
    M["NTailFlows"] = str(len(tcross))
    kmin = min(tcross, key=lambda k: tcross[k]["first"][1]); kmax = max(tcross, key=lambda k: tcross[k]["first"][1])
    M["TailMinBr"] = br(tcross[kmin]); M["TailMaxBr"] = br(tcross[kmax])
    mids = [Dv.mid(c) for c in tcross.values()]
    M["TailSpread"] = fix(max(mids) / min(mids), 1, "up")
    M["TGTail"] = br(tails["tg"]); M["TGkTail"] = br(tails["tg_k2"])
    # mach
    tg8 = [m for m in D["mach_scaling"]["tg"] if m["Re"] == 800][0]; dp8 = [m for m in D["mach_scaling"]["dipole_lit"] if m["Re"] == 800][0]
    M["TGSlopeOne"] = fix(tg8["slopes"][0], 2); M["TGSlopeTwo"] = fix(tg8["slopes"][1], 2); M["TGSlopeEight"] = fix(tg8["slopes"][3], 2)
    M["TGrSlope"] = fix(tg8["slope_residual"], 2)
    M["TGGrowthSpread"] = fix(100 * max(m["growth_rel_spread"] for m in D["mach_scaling"]["tg"]), 1, "up") + " \\%"
    M["DipMachChange"] = fix(100 * max(max(m["max_change_per_halving"][i] for i in (0, 1, 3)) for m in D["mach_scaling"]["dipole_lit"]), 0, "up") + " \\%"
    ch = [x for x in D["character"]["tg"]]
    M["TGCompShare"] = f"{fix(100 * min(x['comp1'] / (x['comp1'] + x['sol1']) for x in ch), 0, 'dn')}--{fix(100 * max(x['comp1'] / (x['comp1'] + x['sol1']) for x in ch), 0, 'up')} \\%"
    # sensitivity sentences (computed, not typed)
    ctrl = [("tg", "TG"), ("dipole_lit", "the dipole"), ("ctr_s4", "the shielded pair"), ("mix_05", "the two-scale flow")]
    def moved(keys, name, agg="eps_max"):
        cs = [TH[k][agg][name] for k in keys if k in TH]
        return not same_brackets(cs), cs
    res_keys = lambda k: [f"res/{k}/{n}" for n in (32, 48, 64, 96)]
    resw_keys = lambda k: [f"resw/{k}/{n}" for n in (64, 96, 128)]
    def span(cs):
        lo = [c["first"][0] for c in cs if c["kind"] == "crossing"]; hi = [c["first"][1] for c in cs if c["kind"] == "crossing"]
        return (min(lo), max(hi)) if lo else None
    parts = []
    for k, lab in ctrl:
        mt, ct = moved(res_keys(k)[1:], "T_tail")       # 48, 64, 96
        sp = span(ct)
        parts.append((lab, mt, sp, moved(res_keys(k)[1:], "T12")[0]))
    n_same = sum(1 for p in parts if not p[1])
    M["ResNSameTail"] = str(n_same)
    wid = max(p[2][1] / p[2][0] for p in parts if p[2])
    n32 = sum(1 for k, _ in ctrl if not same_brackets([TH[f"res/{k}/{n}"]["eps_max"]["T_tail"] for n in (32, 64)]))
    w128 = [k for k, _ in ctrl if all(f"resw/{k}/{n}" in TH for n in (96, 128))]
    s128 = sum(1 for k in w128 if same_brackets([TH[f"resw/{k}/{n}"]["eps_max"]["T_tail"] for n in (96, 128)]))
    M["ResSentence"] = (f"for $N_x=48$, $64$ and $96$ the $T_{{\\mathrm{{tail}}}}$ bracket is identical for {n_same} of the {len(parts)} flows and all brackets of a flow lie within a factor {fix(wid, 1, 'up')}; "
                        f"the coarsest grid, $N_x=32$, changes it for {n32} flows"
                        + (f", and $N_x=128$ agrees with $N_x=96$ for {s128} of {len(w128)} flows on the Re window it covers" if w128 else "")
                        + ". No value is quoted as converged beyond its bracket.")
    mach_same_tail = sum(1 for k, _ in ctrl if same_brackets([TH[f"mach/{k}/{round(1 / u)}"]["eps_max"]["T_tail"] for u in Dv.MACH_U[k] if f"mach/{k}/{round(1 / u)}" in TH]))
    mach_same_12 = sum(1 for k, _ in ctrl if same_brackets([TH[f"mach/{k}/{round(1 / u)}"]["eps_max"]["T12"] for u in Dv.MACH_U[k] if f"mach/{k}/{round(1 / u)}" in TH]))
    M["MachSentence"] = f"the $T_{{\\mathrm{{tail}}}}$ bracket is unchanged for {mach_same_tail} of {len(ctrl)} flows and the $T_{{12}}$ entry for {mach_same_12} of {len(ctrl)} over the whole range of $u_{{\\mathrm{{ini}}}}$."
    agg_tail = sum(1 for k, _ in ctrl for agg in A.AGGS[1:] if same_brackets([TH[f"mach/{k}/64"][a]["T_tail"] for a in ("eps_max", agg)]))
    agg_12 = sum(1 for k, _ in ctrl for agg in A.AGGS[1:] if same_brackets([TH[f"mach/{k}/64"][a]["T12"] for a in ("eps_max", agg)]))
    tot = len(ctrl) * (len(A.AGGS) - 1)
    M["AggSentence"] = (f"With the r.m.s. spatial norm included this gives {tot} flow--aggregation combinations: $T_{{\\mathrm{{tail}}}}$ keeps its bracket in {agg_tail} of them and $T_{{12}}$ in {agg_12}; "
                        "every deviating entry is listed in Table~\\ref{tab:sens}.")
    nn, nr, nm = TH["norm/none"]["eps_max"], TH["norm/rms"]["eps_max"], TH["norm/max"]["eps_max"]
    M["NormTailNone"] = br(nn["T_tail"]); M["NormTailRms"] = br(nr["T_tail"]); M["NormTwelveRms"] = br(nr["T12"])
    M["NormMaxSame"] = "yes" if same_brackets([nn["T_tail"], nm["T_tail"]]) and same_brackets([nn["T12"], nm["T12"]]) else "no"
    x_r = S["norm/rms"][0][0]["r"]; x_n = S["norm/none"][0][0]["r"]; x_m = S["norm/max"][0][0]["r"]
    M["RmsAmp"] = fix(x_r["u_shape_max"] / x_n["u_shape_max"], 2); M["MaxAmp"] = fix(x_m["u_shape_max"] / x_n["u_shape_max"], 3)
    # predictions
    P = predictions(D, TH, S)
    M["NPred"] = str(len(P)); M["NPredHeld"] = str(sum(1 for p in P if p[2] == "held")); M["NPredFailed"] = str(sum(1 for p in P if p[2] != "held"))
    st = D["descriptor_stats"]["T12"]
    M["SpearAV"] = fix(st["chi_AV"]["spearman"], 2).replace("-", "$-$"); M["NDescFlows"] = str(st["n_with_crossing"])
    M["SpreadAV"] = fix(st["chi_AV"]["spread_scaled"], 0); M["SpreadRaw"] = fix(st["spread_raw"], 1)
    # discussion
    gen = ["mix_025", "mix_05", "mix_1", "rand_1", "rand_2"]
    best = [min(x["r"]["eps_max"]) for k in gen for x in S[f"ref/{k}"][0] if x["p"]["Re"] == 400]
    M["GenericBestMin"] = fix(min(best), 2, "dn"); M["ReGeneric"] = "400"
    rat = []
    for a, b in zip(S["ref/dipole_lit"][0], S["ref/monopole"][0]):
        if a["p"]["Re"] >= 100:
            rat += [a["r"]["eps_max"][i] / b["r"]["eps_max"][i] for i in (0, 1)]
    M["DipMonoRatioMin"] = fix(min(rat), 0, "dn"); M["DipMonoRatioMax"] = fix(max(rat), 0, "up")
    val2 = json.load(open(os.path.join(Dv.DER, "validation.json")))
    M["DipMaxSpeed"] = fix(val2["dipole_max_speed"], 3); M["ShieldInduced"] = sci(val2["shielded_induced_ratio"], 2)
    M["TriAnchorPct"] = fix(100 * (1 / (0.5 * (f5["tri_bbox_ratio_min"] + f5["tri_bbox_ratio_max"])) - 1), 1) + " \\%"
    M["FigMinorDevUp"] = fix(100 * val2["fig5_minor_tick_dev_max"], 1, "up") + " \\%"; M["FigReIntDevUp"] = fix(100 * val2["fig5_re_int_dev_max"], 2, "up") + " \\%"
    ap = os.path.join(Dv.DER, "audit.json")
    if os.path.exists(ap):
        au = json.load(open(ap))
        M["AuditNRuns"] = str(au["n_recomputed"]); M["AuditMaxDev"] = sci(max(au["max_rel_dev"], 1e-16), 1, "up")
        M["AuditNThresh"] = str(au["n_thresholds_checked"]); M["AuditNMismatch"] = str(au["n_threshold_mismatches"])
    elif allow_incomplete:
        for k in ("AuditNRuns", "AuditMaxDev", "AuditNThresh", "AuditNMismatch"):
            M[k] = "n/a"
    else:
        raise SystemExit("run audit/independent_audit.py first")
    import platform, subprocess, numpy, scipy, matplotlib
    M["VerPython"] = platform.python_version(); M["VerNumpy"] = numpy.__version__; M["VerScipy"] = scipy.__version__; M["VerMatplotlib"] = matplotlib.__version__
    # ---- write
    with open(os.path.join(GEN, "macros.tex"), "w") as f:
        f.write("% generated by clbm.macros -- do not edit\n")
        for k in sorted(M):
            if k.startswith("Ver"):
                continue
            assert k.isalpha(), k
            f.write("\\newcommand{\\%s}{%s}\n" % (k, M[k]))
    with open(os.path.join(Dv.DER, "macros.json"), "w") as f:
        json.dump(M, f, indent=1, sort_keys=True)
    tabs = {"tab_paper": tab_paper(TH), "tab_sens": tab_sens(TH), "tab_sensfull": tab_sensfull(TH), "tab_family": tab_family(TH, D), "tab_pairs": tab_pairs(TH), "tab_agg": tab_agg(TH),
            "tab_checks": tabc, "tab_faults": tabf, "tab_fig5": tab_fig5(D), "tab_inventory": tab_inventory(recs),
            "tab_pred": tabular("lp{7.6cm}lp{6.2cm}", ["", "Prediction (registered before the runs that test it)", "Outcome", "Evidence"], [[p[0], p[1], p[2], p[3]] for p in P])}
    for k, v in tabs.items():
        with open(os.path.join(GEN, k + ".tex"), "w") as f:
            f.write(v)
    with open(os.path.join(Dv.DER, "predictions.json"), "w") as f:
        json.dump([dict(id=p[0], text=p[1], outcome=p[2], evidence=p[3]) for p in P], f, indent=1)
    print("macros: %d macros, %d tables" % (len(M), len(tabs)))
    return M


if __name__ == "__main__":
    main(allow_incomplete="--allow-incomplete" in sys.argv)
