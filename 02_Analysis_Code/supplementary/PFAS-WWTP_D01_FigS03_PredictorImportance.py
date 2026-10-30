"""PFAS-WWTP_D01_FigS03_PredictorImportance.py -- Supplementary Fig. 3: the ten most important predictors of each of the four high/low models.

a  ΣPFAS concentration (> 25 ng/L)      b  PFOA concentration (> 6 ng/L)
c  ΣPFAS load (> 0.25 g/day)            d  PFOA load (> 0.05 g/day)
Relative importance (% of total) = permutation importance of the predictor (mean decrease in held-out AUC when it is shuffled;
first 20 random 80/20 splits x 5 shuffles, from PFAS-WWTP_D01_02_FourMedianModels.py) / sum of the positive decreases of the model x 100,
as in Supplementary Table 7. Dot area and the number = relative importance (no size key); colour = predictor group, names and colours as in Supplementary Fig. 13.
Design as in the earlier main-text figure (serif text, dots, values to the right).
Input : 01_Data/02_Processed/PFAS-WWTP_D01_Processed_FourMedianModels_v01.xlsx (sheet Importance_variables)
Output: 04_Figures/PFAS-WWTP_FigS03_D01_PredictorImportance_v01.png, .pdf; 01_Data/02_Processed/PFAS-WWTP_D01_Processed_FigS03_SourceData_v01.xlsx
"""
import os
import textwrap

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_FigS03_D01_PredictorImportance_v01")             # + .png / .pdf
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_FigS03_SourceData_v01.xlsx")
MODEL_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_FourMedianModels_v01.xlsx")
FONT, LETTER = 9, 12
TOP = 10
MODELS = [  # model name in the workbook, panel title
    ("Concentration, total PFAS (SigmaPFAS10)", "ΣPFAS concentration"), ("Concentration, PFOA", "PFOA concentration"),
    ("Load, total PFAS (SigmaPFAS10)", "ΣPFAS load"), ("Load, PFOA", "PFOA load")]
GROUPS = [  # group name, colour, [(variable, name used in the paper)] -- as in Supplementary Fig. 13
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
NAME = {v: n for _, _, items in GROUPS for v, n in items}
GROUP = {v: g for g, _, items in GROUPS for v, _ in items}
COLOUR = {g: c for g, c, _ in GROUPS}
SIZE = 4.0                                                        # dot area (pt^2) per 1% relative importance
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": FONT, "pdf.fonttype": 42})

# ---------------------------------------------------------------- data: relative importance, ten largest per model
imp = pd.read_excel(MODEL_XLSX, sheet_name="Importance_variables")
top = {}
for m, _ in MODELS:
    d = imp[imp.Model == m].copy()
    d["Share"] = 100 * d.AUROC_drop_mean.clip(lower=0) / d.AUROC_drop_mean.clip(lower=0).sum()
    top[m] = d.sort_values("Share", ascending=False).head(TOP)

# ---------------------------------------------------------------- figure (183 mm wide, 2 x 2)
fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 6.2))
fig.subplots_adjust(left=0.22, right=0.97, top=0.965, bottom=0.095, wspace=1.15, hspace=0.12)
for ax, letter, (m, title) in zip(axes.flat, "abcd", MODELS):
    d = top[m]
    y = range(len(d))
    for yi in y:
        ax.plot([-0.35, 1.2], [yi, yi], color="#e8e8e8", linewidth=0.6, zorder=0)
    ax.scatter([0] * len(d), y, s=d.Share * SIZE, c=[COLOUR[GROUP[v]] for v in d.Predictor], linewidths=0, zorder=2)
    for yi, v in zip(y, d.Share):
        ax.text(0.42, yi, f"{v:.1f}", va="center", ha="left")
    ax.set_xlim(-0.35, 1.25)
    ax.set_ylim(len(d) - 0.5, -0.55)
    ax.set_yticks(list(y))
    ax.set_yticklabels([(textwrap.fill(NAME[v], 16) if len(NAME[v]) > 22 else NAME[v]) for v in d.Predictor], linespacing=0.9)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    box = ax.get_position()
    fig.text(0.01 if letter in "ac" else 0.5, box.y1 + 0.005, letter, fontsize=LETTER, fontweight="bold", va="bottom",
             family="sans-serif")

handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6, markeredgewidth=0, color=c, label=g)
           for g, c, _ in GROUPS]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, handletextpad=0.2,
           columnspacing=0.8, labelspacing=0.5)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf")

# ---------------------------------------------------------------- source data
with pd.ExcelWriter(SOURCE_XLSX, engine="openpyxl") as w:
    for (m, title), letter in zip(MODELS, "abcd"):
        d = top[m]
        pd.DataFrame({"Rank": range(1, len(d) + 1), "Predictor": [NAME[v] for v in d.Predictor],
                      "Predictor group": [GROUP[v] for v in d.Predictor], "Decrease in AUC, mean": d.AUROC_drop_mean.values,
                      "Relative importance (% of total)": d.Share.round(1).values}).to_excel(
            w, sheet_name=f"Panel_{letter}", index=False)
print("written", FIG_STEM + ".png")
