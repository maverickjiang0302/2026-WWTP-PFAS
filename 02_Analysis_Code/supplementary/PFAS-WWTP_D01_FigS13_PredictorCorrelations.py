"""PFAS-WWTP_D01_FigS13_PredictorCorrelations.py -- Supplementary Fig. 13: Spearman correlations among the 36 predictors across the 441 training plants.

Missing values are filled as in the models (median for numeric, mode for categorical predictors). Categorical predictors are coded
as numbers: wastewater treatment level 1 = primary, 2 = secondary, 3 = advanced; disinfection status 1 = disinfected;
effluent destination 1 = discharge to another facility or system. Dots mark pairs with |rho| >= 0.7.
Input : 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx
Output: 04_Figures/PFAS-WWTP_FigS13_D01_PredictorCorrelations_v01.png, .pdf; 01_Data/02_Processed/PFAS-WWTP_D01_Processed_FigS13_SourceData_v01.xlsx
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_FigS13_D01_PredictorCorrelations_v01")             # + .png / .pdf
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_FigS13_SourceData_v01.xlsx")
TRAIN_XLSX = os.path.join(PROC, "PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx")
FONT = 9
GROUPS = [  # group name, colour, [(variable, name used in the paper)]
    ("Potential PFAS source facilities", "#D55E00", [
        ("Total_colocated_industrial_facilities", "Total number of facilities"), ("N_facilities_Airports", "Airports"),
        ("N_facilities_Cement_Mfg", "Cement manufacturing"), ("N_facilities_Airports_Part_139", "Certificated commercial airports"),
        ("N_facilities_Chemical_Mfg", "Chemical manufacturing"), ("N_facilities_Cleaning_Product_Mfg", "Cleaning product manufacturing"),
        ("N_facilities_Consumer_Products", "Consumer products"), ("N_facilities_Electronics_Industry", "Electronics"),
        ("N_facilities_Fire_Protection", "Fire protection"), ("N_facilities_Fire_Training", "Fire training"),
        ("N_facilities_Furniture_and_Carpet", "Furniture and carpet"), ("N_facilities_Glass_Products", "Glass products"),
        ("N_facilities_Industrial_Gas", "Industrial gas"), ("N_facilities_Metal_Coating", "Metal coating"),
        ("N_facilities_Metal_Machinery_Mfg", "Metal machinery manufacturing"), ("N_facilities_Mining_and_Refining", "Mining and refining"),
        ("N_facilities_National_Defense", "National defense"), ("N_facilities_Oil_and_Gas", "Oil and gas"),
        ("N_facilities_Paints_and_Coatings", "Paints and coatings"), ("N_facilities_Paper_Mills_and_Products", "Paper mills and products"),
        ("N_facilities_Petroleum", "Petroleum"), ("N_facilities_Plastics_and_Resins", "Plastics and resins"),
        ("N_facilities_Printing", "Printing"), ("N_facilities_Textiles_and_Leather", "Textiles and leather"),
        ("N_facilities_Waste_Management", "Waste management")]),
    ("Wastewater treatment plant characteristics", "#0072B2", [
        ("Design_flow_CWNS_MGD", "Wastewater flow"), ("Effluent_treatment_level", "Wastewater treatment level"),
        ("Disinfection_any", "Disinfection status"), ("Is_upstream_conveyance_plant", "Effluent destination")]),
    ("Sewershed sociodemographic characteristics", "#009E73", [
        ("Service_area_km2", "Service area"), ("Population_served_2020", "Served population"),
        ("Buildings_in_service_area", "Buildings within service area")]),
    ("Land use", "#E69F00", [
        ("Landuse_developed_pct", "Developed land"), ("Landuse_agriculture_pct", "Agricultural land"),
        ("Landuse_wetland_pct", "Wetland"), ("Landuse_water_pct", "Open water")]),
]
CODES = {"Effluent_treatment_level": {"Primary": 1, "Secondary": 2, "Advanced": 3},
         "Disinfection_any": {"No": 0, "Yes": 1}, "Is_upstream_conveyance_plant": {"No": 0, "Yes": 1}}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.default": "regular", "font.size": FONT, "pdf.fonttype": 42})

# ---------------------------------------------------------------- correlations
df = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
variables = [v for _, _, items in GROUPS for v, _ in items]
names = [n for _, _, items in GROUPS for _, n in items]
group_of = [g for g, _, items in GROUPS for _ in items]
colour_of = {g: c for g, c, _ in GROUPS}
X = df[variables].copy()
for v in variables:
    if v in CODES:
        X[v] = X[v].fillna(X[v].mode().iloc[0]).map(CODES[v])
    else:
        X[v] = X[v].fillna(X[v].median())
rho = X.corr(method="spearman").values
k = len(variables)

# ---------------------------------------------------------------- figure
CELL = 6.41 * 0.83 / 40                                            # inches per cell: 40 cells spanned 83% of a 6.41-inch figure
W, H = 6.41, CELL * (k + 3.2)
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
x0 = -0.5 - 0.03 * W / CELL                                         # matrix starts 3% from the left edge
ax.set_xlim(x0, x0 + W / CELL)
ax.set_ylim(k + 1.6, -1.0)
masked = np.where(np.tril(np.ones((k, k), bool), -1), rho, np.nan)
edges = np.arange(k + 1) - 0.5                                     # white lines between cells
im = ax.pcolormesh(edges, edges, np.ma.masked_invalid(masked), cmap="RdBu_r", vmin=-1, vmax=1, edgecolors="white", linewidth=0.6)
ax.set_aspect("equal")
for i in range(k):
    ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, facecolor="#f0f0f0", edgecolor="white", linewidth=0.6))
    ax.text(i + 1.0, i, names[i], va="center", ha="left", fontsize=FONT - 1.8)
ii, jj = np.where((np.abs(masked) >= 0.7))
ax.scatter(jj, ii, s=1.5, c="black", zorder=3)
start = 0                                                         # group colour bars and outlines of group blocks
for g, c, items in GROUPS:
    n = len(items)
    ax.add_patch(Rectangle((-1.5, start - 0.5), 0.75, n, facecolor=c, edgecolor="none"))
    ax.add_patch(Rectangle((start - 0.5, k - 0.5 + 0.25), n, 0.75, facecolor=c, edgecolor="none"))
    if start > 0:
        ax.add_patch(Rectangle((-0.5, start - 0.5), start, n, fill=False, edgecolor="#333333", linewidth=0.6, zorder=4))
    start += n
ax.axis("off")

cax = fig.add_axes([0.52, 1 - 0.075 * 840 / (H * 150), 0.31, 0.022 * 840 / (H * 150)])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
cb.ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
cb.ax.tick_params(labelsize=FONT - 1.8, length=2, width=0.5, pad=1)
cb.set_label("Spearman correlation coefficient", labelpad=2, fontsize=FONT - 1.8)
cb.ax.xaxis.set_label_position("top")
cb.outline.set_linewidth(0.6)
handles = [Patch(facecolor=c, label=g) for g, c, _ in GROUPS]
handles.append(plt.Line2D([], [], marker="o", linestyle="", color="black", markersize=2.5, label="|ρ| ≥ 0.7"))
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.515, 1 - 0.105 * 840 / (H * 150)), frameon=False,
           handlelength=0.9, handleheight=0.9, handletextpad=0.8, labelspacing=0.35, fontsize=FONT - 1.8)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf")
pd.DataFrame(rho, index=names, columns=names).round(3).to_excel(SOURCE_XLSX)
strong = [(names[i], names[j], round(rho[i, j], 2)) for i, j in zip(ii, jj)]
print("written FigS13; pairs with |rho| >= 0.7:", strong)
