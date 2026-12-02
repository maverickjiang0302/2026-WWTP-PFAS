"""PFAS-WWTP_D09-D15_Fig03_ScenarioGroupShares.py -- Fig. 3: sensitivity of the composition of the
populations, community water systems, households on private wells and cropland downstream of high-risk and extreme-risk
WWTPs (Supplementary Fig. 15) to the downstream scenario.

Share (%) of each group in the affected total of its category (y); colour = tier; dots = baseline scenario (20 km downstream, 1 km
buffer on each side of the river; Supplementary Fig. 15), vertical bars = range across the 920 scenarios of 5-50 km downstream (1 km
steps) x 0.25-5 km buffer (0.25 km steps), as in Fig. 2c-j; grey horizontal line = share of the group in the contiguous United States. Groups on the x axis;
a spans the full width, b-d share the second row with widths proportional to their number of groups.
a  population (age, race and ethnicity, income)   b  community water systems by size class
c  households on private wells by Census region   d  cropland by crop group
Input : 01_Data/02_Processed/PFAS-WWTP_D09-D15_Processed_ScenarioGroupsGrid_v03.xlsx (sheet Groups_long;
        PFAS-WWTP_D09-D15_13_ScenarioGroupsGrid.py)
Output: 04_Figures/PFAS-WWTP_Fig03_D09-D15_ScenarioGroupShares_v09.png, .pdf
        01_Data/02_Processed/PFAS-WWTP_D09-D15_Processed_Fig03_SourceData_v09.xlsx
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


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
IN_XLSX = os.path.join(PROC, "PFAS-WWTP_D09-D15_Processed_ScenarioGroupsGrid_v03.xlsx")
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_Fig03_D09-D15_ScenarioGroupShares_v09")
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D09-D15_Processed_Fig03_SourceData_v09.xlsx")
FONT, LETTER = 9, 12
BASE = (20, 1.0)
TIERS = [("P050", "High-risk", "#225ea8", -0.15), ("P075", "Extreme-risk", "#b2182b", 0.15)]   # colours as in Fig. 2
PANELS = [  # category, x label, x max, [(group in data or None = sub-header, label)]
    ("Population", "Share of affected population (%)", 80,
     [(None, "Age"), ("Children (< 18 years)", "Children"), ("Adults (18-64 years)", "Adults"),
      ("Older adults (≥ 65 years)", "Older adults"), (None, "Race and ethnicity"), ("Hispanic", "Hispanic"),
      ("Non-Hispanic White", "White"), ("Non-Hispanic Black", "Black"), ("Non-Hispanic Asian", "Asian"),
      ("Non-Hispanic American Indian", "American Indian"), ("Non-Hispanic other or multiracial", "Other or multiracial"),
      (None, "Income"), ("Low-income", "Low-income"), ("Middle-income", "Middle-income"), ("High-income", "High-income")]),
    ("Community water systems", "Share of affected systems (%)", 60,
     [(None, "System size"), ("Very small (≤ 500)", "Very small"), ("Small (501-3,300)", "Small"),
      ("Medium (3,301-10,000)", "Medium"), ("Large (10,001-100,000)", "Large"), ("Very large (> 100,000)", "Very large")]),
    ("Private wells", "Share of affected households (%)", 45,
     [(None, "Census region"), ("Northeast", "Northeast"), ("Midwest", "Midwest"), ("South", "South"), ("West", "West")]),
    ("Cropland", "Share of affected cropland (%)", 40,
     [("Corn", "Corn"), ("Soybeans", "Soybeans"), ("Wheat", "Wheat"), ("Other grains", "Other grains"),
      ("Cotton", "Cotton"), ("Hay and forage", "Hay and forage"), ("Fruits, vegetables and nuts", "Fruit and vegetables"),
      ("Double crops", "Double crops"), ("Fallow and idle", "Fallow and idle"), ("Other crops", "Other crops")]),  # as defined (Supplementary Table 8)
]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": FONT, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 3, "ytick.major.size": 3, "pdf.fonttype": 42})

# ---------------------------------------------------------------- data
d = pd.read_excel(IN_XLSX, sheet_name="Groups_long")
base = d[(d.D_km == BASE[0]) & (d.W_km == BASE[1])]
stats = d.groupby(["Tier", "Category", "Group"]).Share_affected_pct.agg(["min", "max"]).reset_index()
stats = stats.merge(base[["Tier", "Category", "Group", "Share_affected_pct", "Share_US_pct"]],
                    on=["Tier", "Category", "Group"]).rename(columns={"Share_affected_pct": "Baseline", "min": "Min",
                                                                      "max": "Max", "Share_US_pct": "US_share"})

# ---------------------------------------------------------------- figure (183 mm wide; a on top, b-d below)
YLAB = {c: "Share of affected (%)" for c in ("Population", "Community water systems", "Private wells", "Cropland")}
fig = plt.figure(figsize=(183 / 25.4, 6.7))
LEFT, RIGHT, GAPX = 0.085, 0.99, 0.075
n_grp = {cat: sum(g is not None for g, _ in rows) for cat, _, _, rows in PANELS}
row2 = ["Community water systems", "Private wells", "Cropland"]
unit = (RIGHT - LEFT - 2 * GAPX) / sum(n_grp[c] for c in row2)
boxes = {"Population": [LEFT, 0.63, RIGHT - LEFT, 0.34]}
x = LEFT
for c in row2:
    boxes[c] = [x, 0.2, unit * n_grp[c], 0.26]
    x += unit * n_grp[c] + GAPX
src = []
for k, (cat, _, ymax, rows) in enumerate(PANELS):
    ax = fig.add_axes(boxes[cat])
    groups = [(g, lab) for g, lab in rows if g is not None]
    headers, i = [], 0                                     # sub-headers (population only): label and group span
    for g, lab in rows:
        if g is None and cat == "Population":
            headers.append([lab, i, i])
        elif g is None:
            continue
        else:
            if headers:
                headers[-1][2] = i
            i += 1
    for xi, (grp, lab) in enumerate(groups):
        s_ = stats[(stats.Category == cat) & (stats.Group == grp)].set_index("Tier")
        us = s_.US_share.iloc[0]
        ax.plot([xi - 0.36, xi + 0.36], [us, us], color="0.45", linewidth=1.4, solid_capstyle="butt", zorder=2)
        for tier, tlab, col, dx in TIERS:
            r = s_.loc[tier]
            ax.plot([xi + dx, xi + dx], [r.Min, r.Max], color=col, linewidth=1.8, alpha=0.45, solid_capstyle="round",
                    zorder=3)
            ax.scatter(xi + dx, r.Baseline, s=16, color=col, edgecolor="white", linewidth=0.4, zorder=4)
            src.append({"Panel": "abcd"[k], "Category": cat, "Group": lab, "Tier": tlab, "US_share_pct": round(us, 2),
                        "Baseline_share_pct": round(r.Baseline, 2), "Min_share_pct": round(r.Min, 2),
                        "Max_share_pct": round(r.Max, 2)})
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([lab for _, lab in groups], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, ymax + 1, 20 if ymax > 40 else 10))
    ax.set_ylabel(YLAB[cat])
    ax.tick_params(axis="both", direction="out")
    for lab, i0, i1 in headers:                            # sub-header above its groups, separators between blocks
        ax.text((i0 + i1) / 2, ymax * 0.98, lab, ha="center", va="top", fontweight="bold")
        if i0 > 0:
            ax.axvline(i0 - 0.5, color="0.85", linewidth=0.6, zorder=0)
    b_ = boxes[cat]
    fig.text(b_[0] - (0.075 if cat in ("Population", "Community water systems") else 0.06), b_[1] + b_[3] + 0.01,
             "abcd"[k], fontsize=LETTER, fontweight="bold", va="bottom")

from matplotlib.legend_handler import HandlerTuple
handles = [(Line2D([], [], color=c, alpha=0.45, marker="|", markersize=12, markeredgewidth=2.2, linestyle=""),
            Line2D([], [], color=c, marker="o", markersize=4.5, markeredgecolor="white", markeredgewidth=0.4,
                   linestyle="")) for _, _, c, _ in TIERS] + \
          [Line2D([], [], color="0.45", linewidth=1.4)]
labels = [l for _, l, _, _ in TIERS] + ["Contiguous United States"]
fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=1)}, loc="lower center",
           bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=FONT - 1, handlelength=1.6, columnspacing=2.0,
           handletextpad=0.5)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf", dpi=600)
pd.DataFrame(src).to_excel(SOURCE_XLSX, index=False)
print("written", FIG_STEM)
