"""Exact extraction of the plotted markers of Fig. 5 of [1] (page 033060-24) from the vector graphics of the PDF.

Usage: python -m clbm.fig5 /path/to/base_paper.pdf  ->  data/derived/fig5_markers.csv

Calibration (read from the tick marks of the figure itself): the long x ticks of each panel mark Re = 10 and
Re = 100; the long y ticks mark eps_C = 1e-1, 1e-2, 1e-3. Diamonds (N_C = 1, 2) have a unique centre. Triangles
(N_C = 3) do not: we report the area centroid (the anchor of standard plot-mark triangles) and the bounding-box
centre; the two differ by 1/6 of the triangle height.
"""
import csv
import os
import sys

COLOURS = {1: (0.22353, 0.41569, 0.69412), 2: (0.8549, 0.48627, 0.18824), 3: (0.24314, 0.58824, 0.31765)}
PAGE_INDEX = 23  # PDF page 24 = journal page 033060-24
Y_TOP = 560.0    # Fig. 5 occupies the page below this ordinate (pdfplumber "top" coordinates, points)


def _close(a, b, tol=2e-3):
    return a is not None and len(a) == 3 and all(abs(x - y) < tol for x, y in zip(a, b))


def calibrate(lines, fr):
    """Axis calibration of one panel from its own tick marks: (x at Re=10, x at Re=100, y at eps=1e-1, pt/decade)."""
    # long vertical ticks at the bottom edge (height > 4 pt) inside this frame -> decades of Re
    xt = sorted({round(o["x0"], 3) for o in lines if abs(o["x0"] - o["x1"]) < 1e-6
                 and o["bottom"] - o["top"] > 4.0 and fr["x0"] - 1 < o["x0"] < fr["x1"] + 1})
    assert len(xt) == 2, xt
    # long horizontal ticks at the left edge -> decades of eps; the topmost is the 1e-1 tick
    yt = sorted({round(o["top"], 3) for o in lines if abs(o["top"] - o["bottom"]) < 1e-6
                 and o["x1"] - o["x0"] > 4.0 and abs(o["x0"] - fr["x0"]) < 1.0})
    assert len(yt) == 3, yt
    dec = (yt[2] - yt[0]) / 2.0
    return xt[0], xt[1], yt[0], dec


def to_eps(y, y_m1, dec):
    return 10 ** (-1 - (y - y_m1) / dec)


def to_re(x, x10, x100):
    return 10 ** (1 + (x - x10) / (x100 - x10))


def minor_ticks(pdf_path):
    """Values that the calibration assigns to the short (minor) tick marks; must be 2..9 x 10^k if it is right."""
    import pdfplumber
    page = pdfplumber.open(pdf_path).pages[PAGE_INDEX]
    lines = [o for o in page.lines if o["top"] > Y_TOP]
    rects = sorted([o for o in page.rects if o["top"] > Y_TOP], key=lambda o: o["x0"])
    out = []
    for fr in rects:
        x10, x100, y_m1, dec = calibrate(lines, fr)
        ys = sorted({round(o["top"], 3) for o in lines if abs(o["top"] - o["bottom"]) < 1e-6
                     and 1.0 < o["x1"] - o["x0"] <= 4.0 and abs(o["x0"] - fr["x0"]) < 1.0})
        xs = sorted({round(o["x0"], 3) for o in lines if abs(o["x0"] - o["x1"]) < 1e-6
                     and 1.0 < o["bottom"] - o["top"] <= 4.0 and fr["x0"] - 1 < o["x0"] < fr["x1"] + 1
                     and abs(o["bottom"] - fr["bottom"]) < 1.0})
        out.append(dict(eps=[to_eps(y, y_m1, dec) for y in ys], Re=[to_re(x, x10, x100) for x in xs]))
    return out


def extract(pdf_path):
    import pdfplumber
    page = pdfplumber.open(pdf_path).pages[PAGE_INDEX]
    lines = [o for o in page.lines if o["top"] > Y_TOP]
    rects = sorted([o for o in page.rects if o["top"] > Y_TOP], key=lambda o: o["x0"])
    assert len(rects) == 2, "expected two panel frames"
    rows = []
    for panel, fr in zip(("TG", "dipole"), rects):
        x10, x100, y_m1, dec = calibrate(lines, fr)
        for nc, col in COLOURS.items():
            npts = 5 if nc < 3 else 4
            seen = set()
            for o in page.curves:
                if o["top"] <= Y_TOP or not o.get("fill") or len(o["pts"]) != npts:
                    continue
                if not _close(o.get("non_stroking_color"), col):
                    continue
                if not (fr["x0"] - 2 < o["x0"] and o["x1"] < fr["x1"] + 2):
                    continue
                xc = 0.5 * (o["x0"] + o["x1"])
                ybox = 0.5 * (o["top"] + o["bottom"])
                ycen = ybox if nc < 3 else o["top"] + (2.0 / 3.0) * (o["bottom"] - o["top"])
                key = (round(xc, 2), round(ybox, 2))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(panel=panel, NC=nc, Re_plot=to_re(xc, x10, x100),
                                 eps_centroid=to_eps(ycen, y_m1, dec), eps_bbox=to_eps(ybox, y_m1, dec),
                                 x_pt=xc, y_pt=ybox))
    rows.sort(key=lambda r: (r["panel"], r["NC"], r["Re_plot"]))
    return rows


def main(pdf_path, out="data/derived/fig5_markers.csv"):
    rows = extract(pdf_path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


if __name__ == "__main__":
    rows = main(sys.argv[1])
    from collections import Counter
    print(Counter((r["panel"], r["NC"]) for r in rows))
