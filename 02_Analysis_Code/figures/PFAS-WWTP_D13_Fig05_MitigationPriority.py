"""PFAS-WWTP_D13_Fig05_MitigationPriority.py -- Fig. 5: share of the downstream population, community water systems,
private wells and cropland protected as high-risk and extreme-risk WWTPs are treated in order of cost-effectiveness for
each of four objectives.

Rows: WWTPs ranked by one objective (population, community water systems, households on private wells or cropland in the
baseline scenario, 20 km downstream and 1 km buffer) per dollar of 20-year GAC cost; units downstream of several WWTPs are
divided equally among them. Columns: receptor protected in that order. A unit counts as protected once all high-risk (or
extreme-risk) WWTPs within 20 km upstream have been treated; ties (no such unit downstream) are treated cheapest first. Diagonal panels (a, f, k, p) = each receptor in its own optimal
order; off-diagonal panels = co-benefits for the other receptors.
x: cumulative share of the 20-year GAC cost (%); y: cumulative share protected (%). Dashed line: protection proportional
to cost (1:1). Shaded bands: range of the high-risk (blue) and extreme-risk (red) curves over 920 downstream scenarios
(5-50 km x 0.25-5 km, as in Fig. 3), each with its own priority order (step 15). Values at 10%, 25% and 50% of the cost are written to the source data (sheet Marked_points).
Input : 01_Data/02_Processed/PFAS-WWTP_D13_Processed_TreatmentCostPriority_v05.xlsx (sheet Priority_curve;
        PFAS-WWTP_D13_10_TreatmentCost.py)
Output: 04_Figures/PFAS-WWTP_Fig05_D13_MitigationPriority_v09.png, .pdf
        01_Data/02_Processed/PFAS-WWTP_D13_Processed_Fig05_SourceData_v09.xlsx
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
IN_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_TreatmentCostPriority_v05.xlsx")
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_Fig05_D13_MitigationPriority_v09")
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_Fig05_SourceData_v09.xlsx")
SENS_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_PrioritySensitivityGrid_v04.xlsx")   # step 15: 920 scenarios
FONT, LETTER = 8, 12
TIERS = [("P050", "High-risk", "#225ea8"), ("P075", "Extreme-risk", "#b2182b")]    # colours as in Figs 2 and 3
PANELS = [("Population", "Population"),
          ("Water_systems", "Community water systems"),
          ("Private_wells", "Private wells"),
          ("Cropland_km2", "Cropland")]
MARKS = [10, 25, 50]                                           # % of cost marked on the curves
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": FONT, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})

# ---------------------------------------------------------------- data
curve = pd.read_excel(IN_XLSX, sheet_name="Priority_curve")
sens = pd.read_excel(SENS_XLSX, sheet_name="Band")
band = sens[sens.Order == "Scenario"].drop(columns="Order").reset_index(drop=True)   # each scenario's own order
curve["Group"] = curve.Tier.map({t: l for t, l, _ in TIERS})
marks = []
for (label, by, rec), g in curve.groupby(["Group", "Ranked_by", "Receptor"]):
    for m in MARKS:
        r = g[g.Cum_cost_pct <= m].iloc[-1]
        marks.append({"Group": label, "Ranked_by": by, "Receptor": rec, "Cost_share_pct": m,
                      "Cost_BUSD": round(r.Cum_cost20_1a_BUSD, 1), "WWTPs": int(r.Rank), "Protected_pct": round(r.Cum_protected_pct, 1)})
marks = pd.DataFrame(marks)

# ---------------------------------------------------------------- figure (183 mm wide, 4 x 4)
ROWLAB = {"Population": "Population", "Water_systems": "Community\nwater systems", "Private_wells": "Private wells",
          "Cropland_km2": "Cropland"}
fig, axes = plt.subplots(4, 4, figsize=(183 / 25.4, 6.11))
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.106, top=0.954, wspace=0.12, hspace=0.2)
for i, (by, _) in enumerate(PANELS):
    for j, (col, title) in enumerate(PANELS):
        ax = axes[i, j]
        ax.plot([0, 100], [0, 100], color="0.55", linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
        for tier, _, color in TIERS:
            b = band[(band.Tier == tier) & (band.Ranked_by == by) & (band.Receptor == col)]
            ax.fill_between(b.Cost_share_pct, b["min"], b["max"], step="post", color=color, alpha=0.15, linewidth=0,
                            zorder=2)
        for tier, label, color in TIERS:
            g = curve[(curve.Group == label) & (curve.Ranked_by == by) & (curve.Receptor == col)]
            ax.step(np.r_[0, g.Cum_cost_pct], np.r_[0, g.Cum_protected_pct], where="post", color=color, linewidth=1.0,
                    zorder=3)
        ax.set_box_aspect(0.75)                               # panel width:height = 4:3
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(0, 101, 25))
        ax.set_yticks(range(0, 101, 25))
        ax.tick_params(direction="out", labelsize=FONT - 1, labelleft=(j == 0), labelbottom=(i == 3))
        if i == 0:
            ax.set_title(title, fontsize=FONT, pad=4)
        if j == 0:
            ax.set_ylabel("Share protected (%)", fontsize=FONT)
        if i == 3:
            ax.set_xlabel("Share of cost (%)", fontsize=FONT)
        pos = ax.get_position()
        if j > 0:
            fig.text(pos.x0 - 0.02, pos.y1 + 0.005, "abcdefghijklmnop"[4 * i + j], fontsize=LETTER, fontweight="bold",
                     va="bottom")

# letters of the first column (a, e, i, m) aligned with the left edge of the y-axis label
fig.canvas.draw()
inv = fig.transFigure.inverted()
for i in range(4):
    x_lab = inv.transform(axes[i, 0].yaxis.label.get_window_extent().get_points())[0, 0]
    fig.text(x_lab, axes[i, 0].get_position().y1 + 0.005, "aeim"[i], fontsize=LETTER, fontweight="bold", va="bottom")

handles = [Line2D([], [], color=c, linewidth=1.2, label=l) for _, l, c in TIERS] + \
          [Line2D([], [], color="0.55", linewidth=0.7, linestyle=(0, (3, 2)), label="Proportional to cost")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=3, frameon=False, fontsize=FONT - 1,
           handlelength=1.8, columnspacing=1.2)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf", dpi=600)
with pd.ExcelWriter(SOURCE_XLSX, engine="openpyxl") as w:
    marks.to_excel(w, sheet_name="Marked_points", index=False)
    band.round(3).to_excel(w, sheet_name="Band", index=False)
    curve[["Group", "Ranked_by", "Receptor", "Rank", "CWNS_ID", "Flow_MGD", "Cum_cost20_1a_BUSD", "Cum_cost_pct", "Cum_protected",
           "Cum_protected_pct"]].round(4).to_excel(w, sheet_name="Curves", index=False)
print(marks[marks.Cost_share_pct == 10].pivot_table(index=["Group", "Ranked_by"], columns="Receptor", values="Protected_pct").to_string())
print(marks.pivot_table(index="Group", columns="Cost_share_pct", values="Cost_BUSD", aggfunc="first").to_string())
