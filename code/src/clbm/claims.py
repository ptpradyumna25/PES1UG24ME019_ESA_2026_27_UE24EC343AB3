"""Script check of every universal or qualitative statement of the report ("all", "every", "no", "never", ...).

Usage: python -m clbm.claims  -> data/derived/claims.json ; exit code 1 if any claim is false.
Each entry: (where in the report, statement, truth value computed from the data).
"""
import json
import os
import sys

import numpy as np

from . import analysis as A
from . import derive as Dv
from . import jobs as J


def main():
    recs = A.load_all()
    S = Dv.named_sweeps(recs)
    TH = json.load(open(os.path.join(Dv.DER, "thresholds.json")))
    D = json.load(open(os.path.join(Dv.DER, "derived.json")))
    T = lambda k, n, agg="eps_max": TH[k][agg][n]
    C = []
    add = lambda where, text, ok: C.append(dict(where=where, claim=text, ok=bool(ok)))
    fam = Dv.FAM
    j0 = [k for k in fam if fam[k][0] == "J0"]
    # --- verification statements
    add("Sec. 3", "no run produced a non-finite value", D["inventory"]["n_invalid"] == 0)
    add("Sec. 3", "state-vector norm below 1 in every run", D["inventory"]["gnorm_max"] < 1.0)
    add("Sec. 3 / App. A", "no orphan results and no missing jobs", not D["inventory"]["orphans"] and D["inventory"]["missing"] == 0)
    add("Sec. 3", "all markers of Fig. 5 were compared", D["fig5"]["n_markers"] == D["fig5"]["n_markers_in_figure"])
    add("Sec. 3", "ratio ours/paper within 1 % for all markers (acceptance criterion C-06 A)", D["fig5"]["max_abs_dev"] <= 0.01)
    fi = json.load(open(os.path.join(Dv.DER, "fault_injection.json")))
    add("Sec. 3", "each injected fault makes both runners fail; the clean copy passes", fi["clean_passes"] and fi["n_detected"] == fi["n_faults"])
    ts = json.load(open(os.path.join(Dv.DER, "test_summary.json")))
    add("Sec. 3", "all automated tests pass", ts["failed"] == 0 and ts["passed"] > 0 and ts["skipped"] == 0)
    # --- Section 4.1
    add("Sec. 4.1", "TG has no T12 crossing under the rule of [1] at either beta", T("paper34/tg", "T12")["kind"] == "bound_above" and T("paper12/tg", "T12")["kind"] == "bound_above")
    add("Sec. 4.1", "the dipole has a T12 crossing at both beta", T("paper34/dipole", "T12")["kind"] == "crossing" and T("paper12/dipole", "T12")["kind"] == "crossing")
    f = lambda k: T(k, "T_first5")
    add("Sec. 4.1", "T_first(5) is lower for TG than for the dipole at both resolutions",
        all(f(a)["kind"] == "crossing" and f(b)["kind"] == "crossing" and f(a)["bracket"][1] <= f(b)["bracket"][0] for a, b in (("paper34/tg", "paper34/dipole"), ("paper12/tg", "paper12/dipole"))))
    add("Sec. 4.1", "T_all(5) exists for the dipole and is only a bound for TG (both beta)",
        all(T(f"{p}/dipole", "T_all5")["kind"] == "crossing" and T(f"{p}/tg", "T_all5")["kind"] == "bound_above" for p in ("paper34", "paper12")))
    sw = S["paper34/tg"][0]
    add("Sec. 4.1", "for TG the best order is between 3 and 5 at every Re >= 100 of the beta = 3/4 sweep ('falls to about 4, then rises')",
        all(3 <= int(np.argmin(x["r"]["eps_max"])) + 1 <= 5 for x in sw if x["p"]["Re"] >= 100))
    # --- Section 4.2
    prem = D["premise"]
    add("Sec. 4.2", "periodised s = pi/2 pairs (shielded and Gaussian-vorticity) and the single vortex do not move (< 1e-6 sigma, every Re)",
        all(x["disp_max_sigma"] < 1e-6 for k in ("ctr_s2", "lamb_s2", "monopole") for x in prem[k]))
    add("Sec. 4.2", "the literal dipole of [1] moves less than every translating pair at every Re >= 100",
        max(x["disp_end_sigma"] for x in prem["dipole_lit"] if x["Re"] >= 100) < min(x["disp_end_sigma"] for k in ("ctr_s4", "lamb_s4", "ctr_s38", "ctr_s4_thin") for x in prem[k] if x["Re"] >= 100))
    # --- Section 4.3
    add("Sec. 4.3", "all J = 0 flows with a measurable error lack a T12 crossing",
        all(T(f"ref/{k}", "T12")["kind"] in ("bound_above", "none_valid") for k in j0) and sum(1 for k in j0 if T(f"ref/{k}", "T12")["kind"] == "bound_above") == 4)
    trans = ["ctr_s38", "ctr_s4", "ctr_s4_thin", "lamb_s4"]
    shield_trans = ["ctr_s38", "ctr_s4", "ctr_s4_thin"]
    add("Sec. 4.3", "the shielded translating pairs lack a T12 crossing (rho_1 below one at every Re)",
        all(T(f"ref/{k}", "T12")["kind"] == "bound_above" and all(x["r"]["eps_max"][1] < x["r"]["eps_max"][0] for x in S[f"ref/{k}"][0]) for k in shield_trans))
    others = [k for k in fam if k not in trans and T(f"ref/{k}", "T12")["kind"] == "crossing"]
    add("Sec. 4.3 / 5", "the translating pairs have the latest T12 crossing or none: lamb_s4 crosses above every non-translating flow that crosses",
        T("ref/lamb_s4", "T12")["kind"] == "crossing" and all(T("ref/lamb_s4", "T12")["first"][0] >= T(f"ref/{k}", "T12")["first"][1] for k in others))
    add("Sec. 4.3", "the shear flow has errors at round-off for every order and Re", all(max(x["r"]["eps_max"]) < A.EPS_FLOOR for x in S["ref/shear"][0]))
    add("Sec. 4.3", "every flow except the shear flow has a T_tail crossing", all(T(f"ref/{k}", "T_tail")["kind"] == "crossing" for k in fam if k != "shear"))
    add("Sec. 4.3", "no T_tail crossing of the family is marginal", all(not T(f"ref/{k}", "T_tail")["marginal"] for k in fam if k != "shear"))
    tm = {k: Dv.mid(T(f"ref/{k}", "T_tail")) for k in fam if k != "shear"}
    j0m = [tm[k] for k in j0 if k in tm]; j1m = [tm[k] for k in tm if k not in j0]
    add("Sec. 4.3", "the T_tail ranges of the two classes overlap (classes are interleaved)", min(j0m) <= max(j1m) and min(j1m) <= max(j0m))
    a, b = T("ref/tg", "T_tail")["first"], T("ref/tg_k2", "T_tail")["first"]
    a5, b5 = T("ref/tg", "T_first5")["bracket"], T("ref/tg_k2", "T_first5")["bracket"]
    add("Sec. 4.3", "TG with doubled wavenumber has exactly twice the T_tail and T_first(5) brackets of TG",
        (b[0], b[1]) == (2 * a[0], 2 * a[1]) and (b5[0], b5[1]) == (2 * a5[0], 2 * a5[1]))
    # --- Section 4.4
    ch = D["character"]
    add("Sec. 4.4", "TG's first-order error is mostly compressible and the dipole's mostly solenoidal (every Re >= 100)",
        all(x["comp1"] > x["sol1"] for x in ch["tg"]) and all(x["sol1"] > x["comp1"] for x in ch["dipole_lit"] if x["Re"] >= 100))
    # --- Discussion
    gen = ["mix_025", "mix_05", "mix_1", "rand_1", "rand_2"]
    e = lambda k, Re, i: [x for x in S[f"ref/{k}"][0] if x["p"]["Re"] == Re][0]["r"]["eps_max"][i]
    add("Sec. 5", "at Re = 400 the dipole's errors (orders 1-3) are above the single vortex's and below every generic field's",
        all(e("monopole", 400, i) < e("dipole_lit", 400, i) < min(e(k, 400, i) for k in gen) for i in (0, 1, 2)))
    with open(os.path.join(Dv.DER, "claims.json"), "w") as fh:
        json.dump(C, fh, indent=1)
    bad = [c for c in C if not c["ok"]]
    print(f"claims: {len(C)} checked, {len(bad)} false")
    for c in bad:
        print("  FALSE:", c["where"], "-", c["claim"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
