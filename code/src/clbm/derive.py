"""Raw results -> derived tables (data/derived/*.json, *.csv). Everything the report states is computed here.

Usage: python -m clbm.derive [--allow-incomplete]
"""
import csv
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

from . import analysis as A
from . import jobs as J
from . import model as M

ROOT = A.ROOT
DER = os.path.join(ROOT, "data", "derived")
FAM = dict(J.FAMILY); FAM.update(J.EXTRA_FAMILY)
MACH_U = {k: ([1 / 32, 1 / 64, 1 / 128, 1 / 256] if k in ("tg", "dipole_lit") else [1 / 32, 1 / 64, 1 / 128]) for k in J.CONTROL_FLOWS}
RES_N = [32, 48, 64, 96, 128]
TAIL = (8, 12)   # orders of the tail slope (C-09)


def named_sweeps(recs):
    """key -> (records sorted by Re, expected Re list)."""
    S = {}
    re34 = sorted(J.RE_FIG5 + J.RE_EXT34)
    for nm, f in (("tg", J.TG), ("dipole", J.DIP)):
        S[f"paper34/{nm}"] = (A.sweep(recs, f, kind="paper", beta=0.75, convention="table", u0=1.0), re34)
        S[f"paper12/{nm}"] = (A.sweep(recs, f, kind="paper", beta=0.5, convention="table", u0=1.0), J.RE_HALF)
    for k, (_, f) in FAM.items():
        S[f"ref/{k}"] = (A.sweep(recs, f, kind="free", Nx=J.NREF, u_ini=J.UREF), J.RE_FREE)
    for k in J.CONTROL_FLOWS:
        f = FAM[k][1]
        for u in MACH_U[k]:
            sw = [x for x in A.sweep(recs, f, kind="free", Nx=J.NREF, u_ini=u) if x["p"]["Re"] in J.RE_FREE2]
            S[f"mach/{k}/{round(1 / u)}"] = (sw, J.RE_FREE2)
        for n in RES_N:
            grid = J.RE_WINDOW if n == 128 else J.RE_FREE2
            sw = [x for x in A.sweep(recs, f, kind="free", Nx=n, u_ini=J.UREF) if x["p"]["Re"] in grid]
            S[f"res/{k}/{n}"] = (sw, grid)
            sw = [x for x in A.sweep(recs, f, kind="free", Nx=n, u_ini=J.UREF) if x["p"]["Re"] in J.RE_WINDOW]
            S[f"resw/{k}/{n}"] = (sw, J.RE_WINDOW)
    for nm in ("rms", "max"):
        S[f"norm/{nm}"] = (A.sweep(recs, dict(name="dipole", norm=nm), kind="paper", beta=0.75), J.RE_NORM)
    S["norm/none"] = ([x for x in S["paper34/dipole"][0] if x["p"]["Re"] in J.RE_NORM], J.RE_NORM)
    S["norm/tg"] = ([x for x in S["paper34/tg"][0] if x["p"]["Re"] in J.RE_NORM], J.RE_NORM)
    return S


def tail_slopes(eps):
    lo, hi = TAIL
    return np.array([A.gamma_fit(row[lo - 1:hi], hi - lo + 1)[0] for row in eps])


def thresholds(sw, agg="eps_max"):
    """All registered thresholds of one sweep under one time aggregation (C-05, C-09)."""
    Re, eps, bad = A.table(sw, agg)
    out = dict(n=len(Re), Re_min=float(Re[0]), Re_max=float(Re[-1]), invalid=bad)
    B12 = A.band(Re, eps, 12)
    out["pairs"] = {str(n): p for n, p in B12["pairs"].items()}
    B5 = A.band(Re, eps, 5)
    out["T12"] = B12["pairs"][1]
    out["T_first5"], out["T_all5"] = B5["T_first"], B5["T_all"]
    out["T_first12"], out["T_all12"] = B12["T_first"], B12["T_all"]
    c5, g5 = A.gamma_threshold(Re, eps, 5)
    c12, g12 = A.gamma_threshold(Re, eps, 12)
    gt = tail_slopes(eps)
    out["T_gamma5"], out["T_gamma12"] = c5, c12
    out["T_tail"] = A.classify(A.upward_crossings(Re, gt))
    out["gamma5"], out["gamma12"], out["gamma_tail"] = g5.tolist(), g12.tolist(), gt.tolist()
    out["gamma5_rms_resid"] = [A.gamma_fit(r, 5)[1] for r in eps]
    out["Re"] = Re.tolist()
    out["n_opt"] = A.n_opt(eps).tolist()
    out["resolved_all"] = bool(np.all(eps >= A.EPS_FLOOR))
    out["eps_max_over_orders_at_Remax"] = eps[-1].tolist()
    return out


def mid(c):
    """Geometric midpoint of the first-crossing bracket, or None."""
    if c.get("kind") == "crossing":
        f = c["first"] if "first" in c else c["bracket"]
        return math.sqrt(f[0] * f[1]) if f[0] else None
    return None


def interp(c):
    """Interpolated point estimate of the first crossing (labelled as interpolated wherever it is used), or None."""
    if c.get("kind") == "crossing":
        return (c["first"] if "first" in c else c["bracket"])[2]
    return None


def _json(obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    return json.dumps(obj, indent=1, sort_keys=True, default=conv).replace("NaN", "null")


def write(name, obj):
    os.makedirs(DER, exist_ok=True)
    with open(os.path.join(DER, name), "w") as f:
        f.write(_json(obj) + "\n")


def fig5_comparison(S):
    rows = list(csv.DictReader(open(os.path.join(DER, "fig5_markers.csv"))))
    out = []
    for r in rows:
        key = "paper34/tg" if r["panel"] == "TG" else "paper34/dipole"
        R = round(float(r["Re_plot"])); nc = int(r["NC"])
        x = [y for y in S[key][0] if y["p"]["Re"] == R]
        if not x:
            continue
        e129 = x[0]["r"]["eps_max"][nc - 1] * x[0]["p"]["u_ini"] * R ** 0.75
        out.append(dict(panel=r["panel"], NC=nc, Re=R, eps_ours_eq129=e129, eps_paper_centroid=float(r["eps_centroid"]),
                        eps_paper_bbox=float(r["eps_bbox"]), ratio_ours_over_paper_centroid=e129 / float(r["eps_centroid"]),
                        ratio_ours_over_paper_bbox=e129 / float(r["eps_bbox"])))
    with open(os.path.join(DER, "fig5_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader()
        for o in out:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in o.items()})
    rc = np.array([o["ratio_ours_over_paper_centroid"] for o in out])
    tri = np.array([o["ratio_ours_over_paper_bbox"] for o in out if o["NC"] == 3])
    return dict(n_markers=len(out), n_markers_in_figure=len(rows), ratio_min=float(rc.min()), ratio_max=float(rc.max()),
                max_abs_dev=float(np.abs(rc - 1).max()), tri_bbox_ratio_min=float(tri.min()), tri_bbox_ratio_max=float(tri.max()),
                n_tri=int(len(tri)), re_min=min(o["Re"] for o in out), re_max=max(o["Re"] for o in out))


def convention_comparison(recs):
    """A_conv / A_per: ratio ours/paper under Eq. (130b) amplitude and with a periodised dipole (N_C = 1..3)."""
    rows = list(csv.DictReader(open(os.path.join(DER, "fig5_markers.csv"))))
    pub = {(r["panel"], int(r["NC"]), round(float(r["Re_plot"]))): float(r["eps_centroid"]) for r in rows}
    out = {}
    for label, panel, sw in (("eq130_tg", "TG", A.sweep(recs, J.TG, kind="paper", convention="eq130")),
                             ("eq130_dipole", "dipole", A.sweep(recs, J.DIP, kind="paper", convention="eq130")),
                             ("periodised_dipole", "dipole", A.sweep(recs, dict(name="dipole", images=2), kind="paper"))):
        rat = []
        for x in sw:
            R = round(x["p"]["Re"])
            for nc in (1, 2, 3):
                if (panel, nc, R) in pub:
                    rat.append(x["r"]["eps_max"][nc - 1] * x["p"]["u_ini"] * R ** 0.75 / pub[(panel, nc, R)])
        out[label] = dict(n=len(rat), ratio_min=min(rat), ratio_max=max(rat))
    return out


def premise_table():
    out = {}
    for fn in sorted(glob.glob(os.path.join(ROOT, "data", "raw_premise", "*.json"))):
        d = json.load(open(fn))
        r, p = d["payload"]["result"], d["payload"]["params"]
        out.setdefault(d["label"], []).append(dict(Re=p["Re"], Nx=p["Nx"], disp_end_sigma=r["core_disp_end"] / r["sigma_lattice"],
                                                   disp_max_sigma=r["core_disp_max"] / r["sigma_lattice"],
                                                   disp_end_lattice=r["core_disp_end"], disp_end_box=r["core_disp_end"] / p["Nx"]))
    for k in out:
        out[k].sort(key=lambda x: x["Re"])
    return out


def scaling_at(S, k, Re, orders=(1, 2, 3, 8)):
    """Mach series at fixed Re: eps_N and tail growth factor per u_ini; log-log slopes of eps_N in u_ini."""
    us, E, growth, rres = [], [], [], []
    for u in MACH_U[k]:
        x = [y for y in S[f"mach/{k}/{round(1 / u)}"][0] if y["p"]["Re"] == Re]
        if not x or x[0]["r"]["status"] != "ok":
            continue
        e = x[0]["r"]["eps_max"]
        us.append(u); E.append([e[n - 1] for n in orders]); growth.append(e[11] / e[10]); rres.append(max(x[0]["r"]["sampled"]["r"]))
    E = np.array(E)
    out = dict(Re=Re, u=us, orders=list(orders), eps=E.tolist(), growth=growth, shape_residual=rres)
    if len(us) >= 2:
        out["slopes"] = [A.loglog_slope(us, E[:, i]) for i in range(len(orders))]
        out["slope_residual"] = A.loglog_slope(us, rres)
        out["growth_rel_spread"] = float(max(growth) / min(growth) - 1)
        # largest relative change of eps_N per halving of u_ini
        out["max_change_per_halving"] = [float(np.max(np.abs(E[1:, i] / E[:-1, i] - 1))) for i in range(len(orders))]
    return out


def main(allow_incomplete=False):
    recs = A.load_all()
    S = named_sweeps(recs)
    incomplete = {k: (len(sw), len(exp)) for k, (sw, exp) in S.items() if [x["p"]["Re"] for x in sw] != [float(r) for r in sorted(exp)]}
    if incomplete and not allow_incomplete:
        raise SystemExit(f"incomplete sweeps: {incomplete}")
    D = dict(incomplete=incomplete)
    # ---- inventory, validity, norm bound, conservation
    G = J.groups()
    ids = {j["id"] for g in G.values() for j in g}
    stored = {r["id"] for r in recs}
    D["inventory"] = dict(n_jobs_defined=len(ids), n_stored=len(stored), orphans=sorted(stored - ids), missing=len(ids - stored),
                          n_invalid=sum(1 for r in recs if r["r"]["status"] != "ok"),
                          cpu_hours=sum(r["meta"]["elapsed_s"] for r in recs) / 3600.0,
                          code_hashes=sorted({r["meta"]["code_hash"] for r in recs}),
                          gnorm_max=max(r["r"]["gnorm_max"] for r in recs),
                          gnorm_max_paper=max(r["r"]["gnorm_max"] for r in recs if r["rule"]["kind"] == "paper"),
                          conservation_drift_max=max(r["r"]["conservation_drift"] for r in recs),
                          Re_max=max(r["p"]["Re"] for r in recs), Nx_max=max(r["p"]["Nx"] for r in recs),
                          T_max=max(r["p"]["T"] for r in recs))
    # ---- thresholds
    TH = {}
    for k, (sw, exp) in S.items():
        if len(sw) < 3:
            continue
        TH[k] = {agg: thresholds(sw, agg) for agg in A.AGGS}
    write("thresholds.json", TH)
    # ---- reproduction of [1]
    D["fig5"] = fig5_comparison(S)
    D["conventions"] = convention_comparison(recs)
    D["table4"] = [M.params_paper(Re) for Re in (100, 250, 20, 150)]
    # ---- premise diagnostics
    D["premise"] = premise_table()
    tg_ref = S["ref/tg"][0]
    D["tg_premise"] = dict(r_max_min=min(max(x["r"]["sampled"]["r"]) for x in tg_ref), r_max_max=max(max(x["r"]["sampled"]["r"]) for x in tg_ref),
                           comp_ke_frac_max=max(max(x["r"]["sampled"]["ecomp_frac"]) for x in tg_ref))
    # ---- character of the N_C = 1, 2 error (sampled maxima), per flow and Re
    ch = {}
    for k in FAM:
        ch[k] = []
        for x in S[f"ref/{k}"][0]:
            s = x["r"]["sampled"]
            ec, es = np.array(s["e_comp"]), np.array(s["e_sol"])
            ch[k].append(dict(Re=x["p"]["Re"], comp1=float(ec[:, 0].max()), sol1=float(es[:, 0].max()), comp2=float(ec[:, 1].max()), sol2=float(es[:, 1].max())))
    D["character"] = ch
    # ---- descriptors and P6 statistics
    desc = {k: A.descriptors(f) for k, (_, f) in FAM.items()}
    D["descriptors"] = desc
    reg = [k for k in J.FAMILY if J.FAMILY[k][0] == "J1"]     # the registered J != 0 flows of P6
    stats = {}
    for tname in ("T12", "T_gamma5", "T_tail"):
        pts = [(k, interp(TH[f"ref/{k}"]["eps_max"][tname])) for k in reg if f"ref/{k}" in TH]   # interpolated estimates
        have = [(k, t) for k, t in pts if t]
        T = np.array([t for _, t in have])
        st = dict(n_with_crossing=len(have), n_flows=len(pts), without=[k for k, t in pts if not t], spread_raw=float(T.max() / T.min()))
        for key in ("chi_rms", "chi_AV", "A_adv"):
            x = np.array([desc[k][key] for k, _ in have])
            st[key] = dict(spearman=A.spearman(T, x), spread_scaled=float((T * x).max() / (T * x).min()))
        stats[tname] = st
    D["descriptor_stats"] = stats
    # ---- tail universality (P7a, P8)
    tails = {k: mid(TH[f"ref/{k}"]["eps_max"]["T_tail"]) for k in FAM if f"ref/{k}" in TH}
    reg_t = {k: v for k, v in tails.items() if k in J.FAMILY and v}
    D["tail"] = dict(mid=tails, n_registered_with_crossing=len(reg_t), min=min(reg_t.values()), max=max(reg_t.values()),
                     spread=max(reg_t.values()) / min(reg_t.values()), argmin=min(reg_t, key=reg_t.get), argmax=max(reg_t, key=reg_t.get))
    t12 = {k: mid(TH[f"ref/{k}"]["eps_max"]["T12"]) for k in FAM if f"ref/{k}" in TH}
    t12c = {k: v for k, v in t12.items() if v}
    D["t12"] = dict(mid=t12, n_with_crossing=len(t12c), min=min(t12c.values()), max=max(t12c.values()),
                    no_crossing=[k for k, v in t12.items() if not v and TH[f"ref/{k}"]["eps_max"]["T12"]["kind"] == "bound_above"],
                    undefined=[k for k in t12 if TH[f"ref/{k}"]["eps_max"]["T12"]["kind"] == "none_valid"])
    # ---- Mach scaling and resolution
    D["mach_scaling"] = {k: [scaling_at(S, k, Re) for Re in (200, 800, 1600)] for k in J.CONTROL_FLOWS}
    write("derived.json", D)
    # ---- flat CSV of the main thresholds (one line per sweep and aggregation)
    with open(os.path.join(DER, "thresholds_flat.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sweep", "aggregation", "threshold", "kind", "Re_lo", "Re_hi", "Re_interpolated", "marginal", "n_upward_crossings", "Re_grid_min", "Re_grid_max"])
        for k in sorted(TH):
            for agg in A.AGGS:
                t = TH[k][agg]
                for name in ("T12", "T_gamma5", "T_gamma12", "T_tail"):
                    c = t[name]; fr = c["first"] or (None, None, None)
                    w.writerow([k, agg, name, c["kind"], fr[0], fr[1], None if fr[2] is None else f"{fr[2]:.4g}", c["marginal"], c["n_cross"], t["Re_min"], t["Re_max"]])
                for name in ("T_first5", "T_all5"):
                    c = t[name]; fr = c.get("bracket") or (None, None, None)
                    w.writerow([k, agg, name, c["kind"], fr[0], fr[1], None if fr[2] is None else f"{fr[2]:.4g}", "", c.get("pair", ""), t["Re_min"], t["Re_max"]])
    # ---- checksums of raw results
    with open(os.path.join(DER, "raw_manifest.sha256"), "w") as f:
        for sub in ("raw", "raw_premise"):
            for fn in sorted(glob.glob(os.path.join(ROOT, "data", sub, "*.json"))):
                d = json.load(open(fn))
                f.write(f"{d['payload_sha256']}  data/{sub}/{os.path.basename(fn)}\n")
    print("derive: %d records, %d sweeps, incomplete: %d" % (len(recs), len(TH), len(incomplete)))
    return D, TH, S


if __name__ == "__main__":
    main(allow_incomplete="--allow-incomplete" in sys.argv)
