"""PFAS-WWTP_D13_Fig04_TreatmentCost.py -- Fig. 4: cost of PFAS treatment of effluent at WWTPs predicted to have high ΣPFAS loads, for four treatment
alternatives (MPCA/Barr & Hazen 2023): GAC, single-use anion exchange (AIX), GAC + AIX, and reverse osmosis + GAC + AIX,
all with tertiary pretreatment and incineration or reactivation of spent media. Plants with an outfall to surface water.

a-d  National capital cost and operation and maintenance (O&M) cost over 20 years (present value at 7%), one panel per
     alternative, for plants with P(high ΣPFAS load) >= 0.5 and >= 0.75; error bars -30% to +50%.
e, f 20-year cost (capital + O&M) by state for the four alternatives, P >= 0.5 (e) and P >= 0.75 (f), states in
     alphabetical order (as in Fig. 1e), same y axis.
Input : 01_Data/02_Processed/PFAS-WWTP_D13_Processed_TreatmentCostPriority_v03.xlsx (step 10)
Output: 04_Figures/PFAS-WWTP_Fig04_D13_TreatmentCost_v03.png, .pdf; 01_Data/02_Processed/PFAS-WWTP_D13_Processed_Fig04_TreatmentCost_SourceData_v03.xlsx
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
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
RAW = os.path.join(PROJ, "01_Data", "01_Raw")             # raw data, one folder per dataset (D##)
PROC = os.path.join(PROJ, "01_Data", "02_Processed")      # processed data and figure/table source data
REF = os.path.join(PROJ, "01_Data", "03_Reference")       # external reference data
FIGS = os.path.join(PROJ, "04_Figures")                   # final figures
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_Fig04_D13_TreatmentCost_v03")             # + .png / .pdf
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_Fig04_TreatmentCost_SourceData_v03.xlsx")
IN_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_TreatmentCostPriority_v03.xlsx")
FONT, LETTER = 9, 12
YLAB_X = 0.028                                              # figure x of the y-axis labels of a, e and f (aligned)
ALTS = [("1a", "GAC", "#3C5488"), ("2a", "AIX", "#E64B35"), ("6a", "GAC + AIX", "#00A087"),   # Nature (NPG) palette
        ("6b", "RO + GAC + AIX", "#4DBBD5")]
TIERS = [("P050", "High-risk"), ("P075", "Extreme-risk")]                # P >= 0.5 and P >= 0.75
PARTS = [("Capital_BUSD", "Capital cost", "#2c7fb8"), ("OM20_BUSD", "Operation and maintenance cost", "#a1dab4")]
STATE_NAMES = {"AL": "Alabama", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
               "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
               "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky",
               "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan",
               "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska",
               "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
               "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
               "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
               "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
               "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}
RATE, YEARS = 0.07, 20
PV = (1 - (1 + RATE) ** -YEARS) / RATE
LOW, HIGH = 0.7, 1.5
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": FONT, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})

# ---------------------------------------------------------------- data
nat = pd.read_excel(IN_XLSX, sheet_name="National_cost")
nat = nat[nat.Flow_class == "All"].copy()
nat["OM20_BUSD"] = nat.OM_BUSD_per_yr * PV
nat = nat.set_index(["Tier", "Alternative"])
state = pd.read_excel(IN_XLSX, sheet_name="State_cost")
state["State_name"] = state.State.map(STATE_NAMES)
names = sorted(state.State_name.unique())                          # alphabetical, as in Fig. 1e
cols = [f"Cost20_{a}_BUSD" for a, *_ in ALTS]
by_tier = {t: state[state.Tier == t].set_index("State_name").reindex(names)[cols] for t, _ in TIERS}

# ---------------------------------------------------------------- figure (183 mm wide)
H_IN = 7.35                                           # figure height (inches); positions below are given in inches


def fy(inches):
    return inches / H_IN


fig = plt.figure(figsize=(183 / 25.4, H_IN))
PX, PW, PY, PH = [0.085, 0.315, 0.545, 0.775], 0.2, fy(5.55), fy(1.55)
ymax = 1.05 * HIGH * nat[[p for p, *_ in PARTS]].max().max()
for k, (a, label, _) in enumerate(ALTS):
    ax = fig.add_axes([PX[k], PY, PW, PH])
    wd = 0.36
    for j, (col, plabel, color) in enumerate(PARTS):
        v = np.array([nat.loc[(t, a), col] for t, _ in TIERS])
        xx = np.arange(len(TIERS)) + (j - 0.5) * wd
        ax.bar(xx, v, width=wd, color=color, lw=0)
        ax.errorbar(xx, v, yerr=[(1 - LOW) * v, (HIGH - 1) * v], fmt="none", ecolor="k", elinewidth=0.5,
                    capsize=1.5, capthick=0.5)
        for xi, vi in zip(xx, v):
            ax.text(xi, 0.3 * vi, f"{vi:,.0f}", rotation=90, ha="center", va="center", fontsize=FONT - 2,
                    color="white" if j == 0 else "k")
    ax.set_xticks(range(len(TIERS)))
    ax.set_xticklabels([tl for _, tl in TIERS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(TIERS) - 0.4)
    ax.set_ylim(0, ymax)
    ax.spines[["top", "right"]].set_visible(False)
    if k == 0:
        ax.set_ylabel("Cost (billion USD)")
        ax.yaxis.set_label_coords(YLAB_X, 0.5, transform=blended_transform_factory(fig.transFigure, ax.transAxes))   # same x as the labels of e and f
    else:
        ax.tick_params(labelleft=False)
    ax.text(0.5, 0.97, label, transform=ax.transAxes, ha="center", va="top", fontweight="bold")
    fig.text(PX[k] - (0.075 if k == 0 else 0.02), PY + PH + fy(0.05), "abcd"[k], fontsize=LETTER, fontweight="bold",
             va="bottom")
fig.legend([Patch(color=c) for _, _, c in PARTS], [pl for _, pl, _ in PARTS], frameon=False, ncol=2,
           fontsize=FONT, loc="upper center", bbox_to_anchor=(0.53, PY - fy(0.2)), handlelength=1, columnspacing=1.2)

# e, f  states: 20-year cost for P >= 0.5 (e) and P >= 0.75 (f), same scale
x = np.arange(len(names))
EH = fy(1.75)
ytop = 1.3 * max(v.max().max() for v in by_tier.values())        # room for the legend
for letter, (tier, tl), y0 in (("e", TIERS[0], fy(3.2)), ("f", TIERS[1], fy(1.2))):
    ax = fig.add_axes([0.085, y0, 0.9, EH])
    for k, ((a, label, color), c) in enumerate(zip(ALTS, cols)):
        ax.scatter(x + 0.2 * (k - 1.5), by_tier[tier][c], s=22, color=color, edgecolor="white", lw=0.25, zorder=3)
    ax.set_xticks(x)
    ax.grid(axis="x", color="0.88", lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.8, len(names) - 0.2)
    ax.set_ylim(0, ytop)
    ax.set_ylabel("Cost (billion USD)")
    ax.yaxis.set_label_coords(YLAB_X, 0.5, transform=blended_transform_factory(fig.transFigure, ax.transAxes))
    ax.spines[["top", "right"]].set_visible(True)                 # full frame for e and f
    ax.text(0.005, 0.97, tl.replace("\n", " "), transform=ax.transAxes, va="top", fontweight="bold")
    if letter == "e":
        ax.tick_params(axis="x", labelbottom=False, length=1.5)
        h = [Line2D([], [], marker="o", ls="", ms=5.5, color=c, mec="white", mew=0.3) for *_, c in ALTS]
        ax.legend(h, [lb for _, lb, _ in ALTS], frameon=False, fontsize=FONT - 1, ncol=4, loc="upper right",
                  handletextpad=0.2, columnspacing=0.8, borderaxespad=0)
    else:
        ax.set_xticklabels(names, rotation=90)
        ax.tick_params(axis="x", length=1.5, pad=1)
    fig.text(0.01, y0 + EH + fy(0.05), letter, fontsize=LETTER, fontweight="bold", va="bottom")

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf", dpi=600)
with pd.ExcelWriter(SOURCE_XLSX, engine="openpyxl") as w:
    t = nat.reset_index()[["Tier", "Alternative", "Label", "Plants", "Capital_BUSD", "OM_BUSD_per_yr", "OM20_BUSD",
                           "Cost20_BUSD"]]
    t.round(2).to_excel(w, sheet_name="a-d_national", index=False)
    for letter, (tier, _) in zip("ef", TIERS):
        by_tier[tier].round(2).to_excel(w, sheet_name=f"{letter}_states_{tier}")
print("written Fig4")
