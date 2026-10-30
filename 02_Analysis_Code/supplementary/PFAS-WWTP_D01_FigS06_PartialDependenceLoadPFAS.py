"""PFAS-WWTP_D01_FigS06_PartialDependenceLoadPFAS.py -- Supplementary Fig. 6: partial dependence of the ΣPFAS mass load model on its six most important predictors.

Model : high/low ΣPFAS mass load (high = > 0.25 g/day, pooled median), random forest (300 trees, balanced class weights)
        refitted on all 441 training plants, same settings as PFAS-WWTP_D01_02_FourMedianModels.py (no design flow).
Order : the six predictors with the largest permutation importance (01_Data/02_Processed/PFAS-WWTP_D01_Processed_FourMedianModels_v01.xlsx, Importance_variables).
Curve : partial dependence = mean predicted probability of the high class over the 441 plants when the predictor is set to a value
        and all other predictors keep each plant's observed value; band / bar = 95% CI from 500 bootstrap resamples of plants.
Design: serif text, sans-serif panel letters, colours by predictor group.
Input : 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx, 01_Data/02_Processed/PFAS-WWTP_D01_Processed_FourMedianModels_v01.xlsx
Output: 04_Figures/PFAS-WWTP_FigS06_D01_PartialDependenceLoadPFAS_v01.png, .pdf; 01_Data/02_Processed/PFAS-WWTP_D01_Processed_FigS06_SourceData_v01.xlsx
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------- settings
FIG = "FigS6"
MODEL = "Load, total PFAS (SigmaPFAS10)"     # model name in Four_median_models.xlsx
COLUMN, CUTOFF = "Load_PFAS10_g_per_day", 0.25
LOAD_MODEL = True                                     # load models do not use design flow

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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_FigS06_D01_PartialDependenceLoadPFAS_v01")             # + .png / .pdf
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_FigS06_SourceData_v01.xlsx")
TRAIN_XLSX = os.path.join(PROC, "PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx")
MODEL_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_FourMedianModels_v01.xlsx")
FONT, LETTER = 9, 12
SEED, TREES, N_BOOT, N_GRID = 42, 300, 500, 40

NAMES = {  # variable -> (name used in the paper, axis unit, group)
    "Total_colocated_industrial_facilities": ("Total number of facilities", "number of facilities", "fac"),
    "N_facilities_Airports": ("Airports", "number of facilities", "fac"),
    "N_facilities_Airports_Part_139": ("Certificated commercial airports", "number of facilities", "fac"),
    "N_facilities_Cement_Mfg": ("Cement manufacturing", "number of facilities", "fac"),
    "N_facilities_Chemical_Mfg": ("Chemical manufacturing", "number of facilities", "fac"),
    "N_facilities_Cleaning_Product_Mfg": ("Cleaning product manufacturing", "number of facilities", "fac"),
    "N_facilities_Consumer_Products": ("Consumer products", "number of facilities", "fac"),
    "N_facilities_Electronics_Industry": ("Electronics", "number of facilities", "fac"),
    "N_facilities_Fire_Protection": ("Fire protection", "number of facilities", "fac"),
    "N_facilities_Fire_Training": ("Fire training", "number of facilities", "fac"),
    "N_facilities_Furniture_and_Carpet": ("Furniture and carpet", "number of facilities", "fac"),
    "N_facilities_Glass_Products": ("Glass products", "number of facilities", "fac"),
    "N_facilities_Industrial_Gas": ("Industrial gas", "number of facilities", "fac"),
    "N_facilities_Metal_Coating": ("Metal coating", "number of facilities", "fac"),
    "N_facilities_Metal_Machinery_Mfg": ("Metal machinery manufacturing", "number of facilities", "fac"),
    "N_facilities_Mining_and_Refining": ("Mining and refining", "number of facilities", "fac"),
    "N_facilities_National_Defense": ("National defense", "number of facilities", "fac"),
    "N_facilities_Oil_and_Gas": ("Oil and gas", "number of facilities", "fac"),
    "N_facilities_Paints_and_Coatings": ("Paints and coatings", "number of facilities", "fac"),
    "N_facilities_Paper_Mills_and_Products": ("Paper mills and products", "number of facilities", "fac"),
    "N_facilities_Petroleum": ("Petroleum", "number of facilities", "fac"),
    "N_facilities_Plastics_and_Resins": ("Plastics and resins", "number of facilities", "fac"),
    "N_facilities_Printing": ("Printing", "number of facilities", "fac"),
    "N_facilities_Textiles_and_Leather": ("Textiles and leather", "number of facilities", "fac"),
    "N_facilities_Waste_Management": ("Waste management", "number of facilities", "fac"),
    "Design_flow_CWNS_MGD": ("Wastewater flow", "million gallons per day", "plant"),
    "Effluent_treatment_level": ("Wastewater treatment level", "", "plant"),
    "Disinfection_any": ("Disinfection status", "", "plant"),
    "Is_upstream_conveyance_plant": ("Effluent destination", "", "plant"),
    "Service_area_km2": ("Service area", "km²", "socio"),
    "Population_served_2020": ("Served population", "people", "socio"),
    "Buildings_in_service_area": ("Buildings within service area", "number of buildings", "socio"),
    "Landuse_developed_pct": ("Developed land", "%", "land"),
    "Landuse_agriculture_pct": ("Agricultural land", "%", "land"),
    "Landuse_wetland_pct": ("Wetland", "%", "land"),
    "Landuse_water_pct": ("Open water", "%", "land"),
}
GROUP_COLOUR = {"fac": "#D55E00", "plant": "#0072B2", "socio": "#009E73", "land": "#E69F00"}
CATEGORY_LABEL = {"Disinfection_any": {"Yes": "Disinfected", "No": "Not\ndisinfected"},
                  "Is_upstream_conveyance_plant": {"No": "No reported\ntransfer", "Yes": "Another facility\nor system"}}
CATEGORY_ORDER = {"Disinfection_any": ["No", "Yes"], "Is_upstream_conveyance_plant": ["No", "Yes"],
                  "Effluent_treatment_level": ["Primary", "Secondary", "Advanced"]}
LIGHT = {"fac": "#F4A582", "plant": "#56B4E9", "socio": "#66C2A5", "land": "#F6C85F"}   # error-bar colours

plt.rcParams.update({                                  # serif text, sans-serif panel letters
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif", "mathtext.default": "regular", "font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
    "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})

# ---------------------------------------------------------------- data and final model
df = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
ALL_X = list(pd.read_excel(TRAIN_XLSX, sheet_name="Variable_dictionary").Variable)
CAT = [c for c in ALL_X if not pd.api.types.is_numeric_dtype(df[c])]
cols = [c for c in ALL_X if not (LOAD_MODEL and c == "Design_flow_CWNS_MGD")]
y = (df[COLUMN].astype(float).values > CUTOFF).astype(int)

X = df[cols].copy()
for c in cols:                                         # missing values: median (numeric) / mode (categorical)
    X[c] = X[c].fillna(X[c].mode().iloc[0] if c in CAT else X[c].median())
A = pd.get_dummies(X, columns=[c for c in cols if c in CAT], dtype=float)
rf = RandomForestClassifier(TREES, class_weight="balanced", n_jobs=-1, random_state=SEED).fit(A, y)

imp = pd.read_excel(MODEL_XLSX, sheet_name="Importance_variables")
top = imp[imp.Model == MODEL].sort_values("AUROC_drop_mean", ascending=False).Predictor.head(6).tolist()
rng = np.random.default_rng(SEED)


def predict_with(c, value):
    """Mean predicted probability per plant when predictor c is set to value for every plant."""
    Z = X.copy()
    Z[c] = value
    Z = pd.get_dummies(Z, columns=[k for k in cols if k in CAT], dtype=float).reindex(columns=A.columns, fill_value=0.0)
    return rf.predict_proba(Z)[:, 1]


def ci(ice):
    """Bootstrap (plants) 95% CI of the mean of each column of ice (plants x values)."""
    idx = rng.integers(0, ice.shape[0], (N_BOOT, ice.shape[0]))
    boots = ice[idx].mean(axis=1)
    return np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


# ---------------------------------------------------------------- partial dependence
rows, panels = [], []
for c in top:
    name, unit, group = NAMES[c]
    if c in CAT:
        levels = [v for v in CATEGORY_ORDER.get(c, sorted(X[c].unique())) if (X[c] == v).any()]
        ice = np.column_stack([predict_with(c, v) for v in levels])
        lo, hi = ci(ice)
        labels = [CATEGORY_LABEL.get(c, {}).get(v, v) for v in levels]
        n = [int((X[c] == v).sum()) for v in levels]
        panels.append(("cat", c, labels, ice.mean(0), lo, hi, n))
        rows += [{"Predictor": name, "Value": l.replace("\n", " "), "Plants": k, "Partial dependence": m, "CI low": a, "CI high": b}
                 for l, k, m, a, b in zip(labels, n, ice.mean(0), lo, hi)]
    else:
        v = X[c].astype(float)
        grid = np.unique(np.quantile(v, np.linspace(0.01, 0.99, N_GRID)))
        ice = np.column_stack([predict_with(c, g) for g in grid])
        lo, hi = ci(ice)
        skewed = v.skew() > 1                           # skewed predictors on a log(1 + x) axis
        panels.append(("num", c, grid, ice.mean(0), lo, hi, skewed))
        rows += [{"Predictor": name, "Value": g, "Plants": "", "Partial dependence": m, "CI low": a, "CI high": b}
                 for g, m, a, b in zip(grid, ice.mean(0), lo, hi)]

# ---------------------------------------------------------------- figure (183 mm wide, 2 x 3)
fig, axes = plt.subplots(2, 3, figsize=(183 / 25.4, 4.6), sharey=True)
fig.subplots_adjust(left=0.08, right=0.99, top=0.94, bottom=0.14, wspace=0.12, hspace=0.62)
ymin = min(p[4].min() for p in panels) - 0.03
ymax = max(p[5].max() for p in panels) + 0.03
for ax, letter, (kind, c, xs, m, lo, hi, extra) in zip(axes.flat, "abcdef", panels):
    name, unit, group = NAMES[c]
    col = GROUP_COLOUR[group]
    if kind == "cat":
        pos = np.arange(len(xs))
        ax.errorbar(pos, m, yerr=[m - lo, hi - m], fmt="o", color=col, ecolor=LIGHT[group], ms=5, elinewidth=1.8, capsize=0)
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{l}\n(n = {k})" for l, k in zip(xs, extra)])
        ax.set_xlim(-0.6, len(xs) - 0.4)
        ax.set_xlabel(name)
    else:
        f = np.log1p if extra else (lambda t: t)
        ax.fill_between(f(xs), lo, hi, color=col, alpha=0.2, linewidth=0)
        ax.plot(f(xs), m, color=col, linewidth=1.5)
        if extra:
            if xs.max() < 1000:
                ticks = [t for t in [0, 1, 3, 10, 30, 100, 300] if xs.min() <= t <= xs.max() * 1.05]
                labels = [f"{t:g}" for t in ticks]
            else:                                       # wide ranges: one label per decade, written as powers of ten
                ticks = [10 ** k for k in range(1, 8) if xs.min() <= 10 ** k <= xs.max() * 1.05]
                labels = [f"$10^{{{k}}}$" for k in range(1, 8) if xs.min() <= 10 ** k <= xs.max() * 1.05]
            ax.set_xticks(np.log1p(ticks))
            ax.set_xticklabels(labels)
        short = unit in ("%", "km²")
        ax.set_xlabel(f"{name} ({unit})" if short else (f"{name}\n({unit})" if unit else name))
    ax.set_ylim(ymin, ymax)
    ax.text(-0.18 if letter in "ad" else -0.06, 1.08, letter, transform=ax.transAxes, fontsize=LETTER,
            fontweight="bold", va="top", family="sans-serif")
for ax in axes[:, 0]:
    ax.set_ylabel("Predicted probability")

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf")
pd.DataFrame(rows).round(4).to_excel(SOURCE_XLSX, index=False)
print("written", FIG, [NAMES[c][0] for c in top])
