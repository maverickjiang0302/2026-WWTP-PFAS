"""PFAS-WWTP_D13_FigS14_TreatmentCostCurves.py -- Supplementary Fig. 14: capital and operation and maintenance (O&M) cost
curves of the four treatment alternatives used in Fig. 4, redrawn from the MPCA report (Barr Engineering & Hazen and
Sawyer 2023, Figs 6-2, 6-3, 6-5, 6-6, 6-8, 6-9, 6-11 and 6-12; municipal wastewater).

Rows: a,b  GAC (Alternative 1a);  c,d  single-use anion exchange, AIX (2a);  e,f  GAC + AIX (6a);  g,h  RO + GAC + AIX (6b).
Left column: capital cost (million USD); right column: annual O&M cost (million USD per year).
Dots: the MPCA cost estimates at 0.1, 1 and 10 MGD (report Tables 6-5 to 6-13). Lines: the fitted curves given in the
report (equations in the caption and in the source data, sheet Fitted_equations). Band and dotted lines: -30% to +50% (AACE Class 5 estimate range).
As in the report, capital costs exclude the tertiary pretreatment (Section 6.5), which Fig. 4 adds; costs are 2023 USD.
Axes are linear over the range of the estimates (0-10 MGD); each column shares its y axis so alternatives compare directly.
Input : 01_Data/02_Processed/PFAS-WWTP_D13_Processed_TreatmentCostPriority_v03.xlsx (sheet Cost_inputs;
        PFAS-WWTP_D13_10_TreatmentCost.py)
Output: 04_Figures/PFAS-WWTP_FigS14_D13_TreatmentCostCurves_v02.png, .pdf
        01_Data/02_Processed/PFAS-WWTP_D13_Processed_FigS14_SourceData_v02.xlsx
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ---------------------------------------------------------------- settings
def project_root(path):
    """Project folder P1_PFAS-WWTP: environment variable PFAS_WWTP_PROJECT if set, otherwise the first folder above
    this script that contains 01_Data."""
    if os.environ.get("PFAS_WWTP_PROJECT"):
        return os.environ["PFAS_WWTP_PROJECT"]
    p = os.path.dirname(os.path.abspath(path))
    while not os.path.isdir(os.path.join(p, "01_Data")):
        if os.path.dirname(p) == p:
            raise FileNotFoundError("project folder with 01_Data not found above " + path)
        p = os.path.dirname(p)
    return p


PROJ = project_root(__file__)
PROC = os.path.join(PROJ, "01_Data", "02_Processed")
FIGS = os.path.join(PROJ, "04_Figures")
IN_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_TreatmentCostPriority_v03.xlsx")
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_FigS14_D13_TreatmentCostCurves_v02")                # + .png / .pdf
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_FigS14_SourceData_v02.xlsx")
FONT, LETTER = 9, 12
LOW, HIGH = 0.7, 1.5                                        # AACE Class 5 range
C_CAP, C_OM = "#2c7fb8", "#41ae76"                          # as in Fig. 4

# fitted curves printed on the MPCA figures (flow Q in MGD, cost in million USD; O&M per year)
#            label             capital: kind, a, b                 O&M: slope, intercept     MPCA figure numbers
ALTS = [("1a", "GAC",            ("power", 10.2, 0.758),  (0.585, 0.567), ("6-2", "6-3")),
        ("2a", "AIX",            ("power", 9.45, 0.851),  (1.23, 0.367),  ("6-5", "6-6")),
        ("6a", "GAC + AIX",      ("linear", 11.1, 3.52),  (0.810, 0.622), ("6-8", "6-9")),
        ("6b", "RO + GAC + AIX", ("linear", 9.29, 1.12),  (1.07, 0.639),  ("6-11", "6-12"))]
XMAX = 10
YCAP = (0, 180, 30)                                         # shared y axes, ending at a tick (max of +50% bounds: 172, 19)
YOM = (0, 20, 5)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": FONT, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})


def capital(q, kind, a, b):
    return a * q ** b if kind == "power" else a * q + b


def fmt(v):
    return f"{v:#.3g}"


inputs = pd.read_excel(IN_XLSX, sheet_name="Cost_inputs")
q = np.linspace(0.1, XMAX, 200)                             # curves drawn over the range of the estimates

# ---------------------------------------------------------------- figure (183 mm wide)
fig, axes = plt.subplots(4, 2, figsize=(183 / 25.4, 8.0), sharex=True)
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.06, top=0.945, wspace=0.24, hspace=0.20)
source = []
for r, (code, label, cap_fit, om_fit, figs) in enumerate(ALTS):
    pts = inputs[inputs.Alternative == code].sort_values("Flow_MGD")
    kind, a, b = cap_fit
    s, c = om_fit
    y_cap = capital(q, kind, a, b)
    y_om = s * q + c
    eq_cap = (f"Capital = {fmt(a)} × $Q^{{{fmt(b)}}}$" if kind == "power" else f"Capital = {fmt(a)} × $Q$ + {fmt(b)}")
    eq_om = f"O&M = {fmt(s)} × $Q$ + {fmt(c)}"
    for col, (ax, y, pv, colour, eq, lim, _) in enumerate(
            [(axes[r, 0], y_cap, pts.Capital_MUSD.values, C_CAP, eq_cap, YCAP, figs[0]),
             (axes[r, 1], y_om, pts.OM_MUSD_per_yr.values, C_OM, eq_om, YOM, figs[1])]):
        ax.fill_between(q, LOW * y, HIGH * y, color=colour, alpha=0.12, linewidth=0, zorder=1)
        ax.plot(q, HIGH * y, color=colour, linewidth=0.6, linestyle=(0, (1.5, 1.5)), zorder=2)
        ax.plot(q, LOW * y, color=colour, linewidth=0.6, linestyle=(0, (1.5, 1.5)), zorder=2)
        ax.plot(q, y, color=colour, linewidth=1.3, zorder=3)
        ax.scatter(pts.Flow_MGD, pv, s=18, color="k", edgecolor="white", linewidth=0.5, zorder=4, clip_on=False)
        ax.text(0.03, 0.97, label, transform=ax.transAxes, va="top", fontweight="bold")
        ax.set_xlim(0, XMAX)
        ax.set_xticks(np.arange(0, XMAX + 1, 2))
        ax.set_ylim(lim[0], lim[1])
        ax.set_yticks(np.arange(lim[0], lim[1] + 0.1, lim[2]))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", labelsize=FONT - 1)
        if r == 3:
            ax.set_xlabel("Design flow, $Q$ (MGD)")
        ax.set_ylabel(["Capital cost\n(million USD)", "O&M cost\n(million USD yr$^{-1}$)"][col], fontsize=FONT)
        pos = ax.get_position()
        fig.text(pos.x0 - 0.075, pos.y1 + 0.004, "abcdefgh"[2 * r + col],
                 fontsize=LETTER, fontweight="bold", va="bottom")
        source.append(pd.DataFrame({"Alternative": f"{code} {label}", "Cost": ["Capital_MUSD", "OM_MUSD_per_yr"][col],
                                    "Flow_MGD": q.round(3), "Fit": y.round(4), "Low_-30pct": (LOW * y).round(4),
                                    "High_+50pct": (HIGH * y).round(4)}))

handles = [Line2D([], [], color="0.25", linewidth=1.3, label="Fitted curve"),
           Line2D([], [], color="k", marker="o", linestyle="none", markersize=4, markeredgecolor="white",
                  label="MPCA estimate"),
           Patch(facecolor="0.85", edgecolor="0.4", linestyle=(0, (1.5, 1.5)), linewidth=0.6,
                 label="−30% to +50%")]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=3, frameon=False, fontsize=FONT - 1,
           handlelength=1.8, columnspacing=1.6, handletextpad=0.5)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf", dpi=600)
with pd.ExcelWriter(SOURCE_XLSX, engine="openpyxl") as w:
    pd.concat(source).to_excel(w, sheet_name="Cost_curves", index=False)
    inputs[["Alternative", "Label", "Flow_MGD", "Capital_MUSD", "OM_MUSD_per_yr"]].to_excel(
        w, sheet_name="MPCA_estimates", index=False)
    pd.DataFrame([{"Alternative": f"{c} {l}", "Capital_fit": ("a*Q^b" if k == "power" else "a*Q+b"),
                   "Capital_a": a, "Capital_b": b, "OM_fit": "s*Q+c", "OM_s": s, "OM_c": cc,
                   "MPCA_figures": " / ".join(f)} for c, l, (k, a, b), (s, cc), f in ALTS]).to_excel(
        w, sheet_name="Fitted_equations", index=False)
print("written FigS14 v02")
