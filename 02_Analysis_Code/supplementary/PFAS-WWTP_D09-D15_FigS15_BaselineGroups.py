"""PFAS-WWTP_D09-D15_FigS15_BaselineGroups.py -- Supplementary Fig. 15: populations, community water systems, households on
private wells and cropland downstream of high-risk and extreme-risk WWTPs in the baseline scenario (20 river km downstream,
1 km on each side of the river), by group (formerly Fig. 2k-n).

a  population (millions): total and by age, race and ethnicity and income   b  community water systems by size class
c  private wells (10^3 households) by Census region              d  cropland (10^3 km2) by crop group
Dots: blue high-risk (P >= 0.5), red extreme-risk (P >= 0.75). Group definitions: Supplementary Table 8.
Input : 01_Data/02_Processed/PFAS-WWTP_D09-D12_Processed_BaselineD20W1_v03.xlsx (step 09);
        01_Data/02_Processed/PFAS-WWTP_D15_Processed_PrivateWellsDownstream_v03.xlsx (step 06b, sheet Baseline_regions)
Output: 04_Figures/PFAS-WWTP_FigS15_D09-D15_BaselineGroups_v05.png, .pdf
        01_Data/02_Processed/PFAS-WWTP_D09-D15_Processed_FigS15_BaselineGroups_SourceData_v05.xlsx
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_FigS15_D09-D15_BaselineGroups_v05")
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D09-D15_Processed_FigS15_BaselineGroups_SourceData_v05.xlsx")
FONT, LETTER = 9, 12
BASE_XLSX = os.path.join(PROC, "PFAS-WWTP_D09-D12_Processed_BaselineD20W1_v03.xlsx")
WELLS_XLSX = os.path.join(PROC, "PFAS-WWTP_D15_Processed_PrivateWellsDownstream_v03.xlsx")   # baseline sheet: Baseline_regions
BASE_D, BASE_W = 20, 1
LOLLI = [  # sheet, panel title, x-axis label, scale, rows top to bottom: (group in step 09, label) or (None, header)
    ("Population_groups", "Population", "Population (millions)", 1e-6,
     [("Total population", "Total"), (None, "Age"), ("Children (< 18 years)", "Children"), ("Adults (18-64 years)", "Adults"),
      ("Older adults (≥ 65 years)", "Older adults"),
      (None, "Race and ethnicity"), ("Hispanic", "Hispanic"), ("Non-Hispanic White", "White"),
      ("Non-Hispanic Black", "Black"), ("Non-Hispanic Asian", "Asian"), ("Non-Hispanic American Indian", "American Indian"),
      ("Non-Hispanic other or multiracial", "Other or multiracial"),
      (None, "Income"), ("Low-income", "Low-income"), ("Middle-income", "Middle-income"), ("High-income", "High-income")]),
    ("Drinking_water", "Community water systems", "Community water systems (number)", 1,
     [("All systems", "Total"), (None, "System size"), ("Very small (≤ 500)", "Very small"), ("Small (501-3,300)", "Small"),
      ("Medium (3,301-10,000)", "Medium"), ("Large (10,001-100,000)", "Large"),
      ("Very large (> 100,000)", "Very large")]),
    ("Baseline_regions", "Private wells", "Private wells (10$^3$ households)", 1e-3,
     [("All regions", "Total"), (None, "Census region"), ("Northeast", "Northeast"), ("Midwest", "Midwest"), ("South", "South"), ("West", "West")]),
    ("Cropland", "Cropland", "Cropland (10$^3$ km$^2$)", 1e-3,
     [("All cropland", "Total"), (None, "Crop group"), ("Corn", "Corn"), ("Soybeans", "Soybeans"), ("Wheat", "Wheat"),
      ("Other grains", "Other grains"), ("Cotton", "Cotton"), ("Hay and forage", "Hay and forage"),
      ("Fruits, vegetables and nuts", "Fruit and vegetables"), ("Double crops", "Double crops"),
      ("Fallow and idle", "Fallow and idle"), ("Other crops", "Other crops")]),  # as defined (Supplementary Table 8)
]
H_IN = 3.85                                          # figure height (inches)


def fy(inches):
    return inches / H_IN


plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": FONT, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})

base = {sheet: pd.read_excel(WELLS_XLSX if sheet == "Baseline_regions" else BASE_XLSX, sheet_name=sheet) for sheet, *_ in LOLLI}

# ---------------------------------------------------------------- figure (183 mm wide): a with c below; b with d below
fig = plt.figure(figsize=(183 / 25.4, H_IN))
C50, C75 = "#225ea8", "#b2182b"
PLOT_W, LABEL_W = 0.30, 0.155                        # widths (figure fraction) of plot and label columns
PITCH = 0.118                                        # row spacing (inches, same in a-d)
GAP = 0.40                                           # space for the x axis of the panel above (inches)
TOP = 3.7                                           # top of a and b (inches)
A_B = TOP - 16 * PITCH
PANEL_POS = [(0.0, A_B, 16 * PITCH),                 # a: left (fraction), bottom and height (inches)
             (0.5, TOP - 7 * PITCH, 7 * PITCH),      # b
             (0.0, A_B - GAP - 6 * PITCH, 6 * PITCH),  # c: directly below a
             (0.5, TOP - 7 * PITCH - GAP - 12 * PITCH, 12 * PITCH)]   # d: directly below b
for j, (sheet, title, xlabel, scale, rows) in enumerate(LOLLI):
    tab = base[sheet].set_index("Group")
    xl, yb, hh = PANEL_POS[j]
    lx = fig.add_axes([xl + LABEL_W, fy(yb), PLOT_W, fy(hh)])
    y = np.arange(len(rows))[::-1].astype(float)
    for yy, (key, lab) in zip(y, rows):
        if key is None:                               # header row
            continue
        v50, v75 = tab.loc[key, "P050"] * scale, tab.loc[key, "P075"] * scale
        lx.hlines(yy, 0, max(v50, v75), color="#c8c8c8", linewidth=1.0, zorder=1)
        lx.scatter([v50], [yy], s=22, color=C50, linewidths=0, zorder=3)
        lx.scatter([v75], [yy], s=22, color=C75, linewidths=0, zorder=3)
    lx.set_yticks(y)
    lx.set_yticklabels([lab for _, lab in rows], fontsize=FONT - 1)
    for tick, (key, lab) in zip(lx.get_yticklabels(), rows):
        if key is None or lab == "Total":
            tick.set_fontweight("bold")
    lx.axhline(y[0] - 0.5, color="0.75", linewidth=0.5, linestyle=(0, (2, 2)))   # separates the total from the groups
    lx.set_ylim(-0.5, len(rows) - 0.5)                  # one row = PITCH inches in every panel
    vmax = tab.loc[[k for k, _ in rows if k], "P050"].max() * scale       # includes the total
    xt = MaxNLocator(nbins=4, steps=[1, 2, 5, 10]).tick_values(0, vmax)
    xt = xt[(xt >= 0) & (xt <= xt[np.searchsorted(xt, vmax)])]   # the axis ends at the first tick >= the largest value
    lx.set_xticks(xt)
    lx.set_xlim(0, xt[-1])
    lx.set_xlabel(xlabel, fontsize=FONT - 1)
    lx.spines[["top", "right"]].set_visible(False)
    lx.tick_params(direction="out", labelsize=FONT - 1)
    lx.tick_params(axis="y", length=0)
    fig.text(xl + 0.005, fy(yb + hh - 0.05), "abcd"[j], fontsize=LETTER, fontweight="bold", va="bottom")
handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=5, markeredgewidth=0, color=C50, label="High-risk"),
           plt.Line2D([], [], marker="o", linestyle="", markersize=5, markeredgewidth=0, color=C75, label="Extreme-risk")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5 + LABEL_W + PLOT_W / 2, fy(0.2)), ncol=2,
           frameon=False, fontsize=FONT - 1, handletextpad=0.3, columnspacing=1.5)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf", dpi=600)
with pd.ExcelWriter(SOURCE_XLSX, engine="openpyxl") as w:
    for j, (sheet, *_rest) in enumerate(LOLLI):
        base[sheet].to_excel(w, sheet_name=f"{'abcd'[j]}_{sheet}", index=False)
print("written", FIG_STEM)
