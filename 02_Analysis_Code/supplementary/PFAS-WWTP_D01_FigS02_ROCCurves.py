"""PFAS-WWTP_D01_FigS02_ROCCurves.py -- Supplementary Fig. 2: ROC curves of the four high/low models on held-out plants.

a  Concentration, SigmaPFAS10 (> 25 ng/L)        b  Concentration, PFOA (> 6 ng/L)
c  Load, SigmaPFAS10 (> 0.25 g/day)              d  Load, PFOA (> 0.05 g/day)
Same data, cut-offs, model and splits as PFAS-WWTP_D01_02_FourMedianModels.py: random forest (300 trees, balanced class weights),
50 stratified random 80/20 plant splits (seed 42), median/mode imputation from the training part; load models without design flow.
Curve = mean ROC over the 50 test sets (true positive rate interpolated on a common false positive rate grid); band = +/- 1 SD.
Input : 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx
Output: 04_Figures/PFAS-WWTP_FigS02_D01_ROCCurves_v01.png, .pdf; 01_Data/02_Processed/PFAS-WWTP_D01_Processed_FigS02_SourceData_v01.xlsx
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedShuffleSplit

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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_FigS02_D01_ROCCurves_v01")             # + .png / .pdf
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_FigS02_SourceData_v01.xlsx")
TRAIN_XLSX = os.path.join(PROC, "PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx")

FONT = 9                 # all text
LETTER = 12              # panel letters
N_SPLITS, SEED, TREES = 50, 42, 300
FLOW_PREDICTOR = "Design_flow_CWNS_MGD"
BLUE, ORANGE = "#2171b5", "#d94701"
MODELS = [  # panel, name, column, cut-off, colour
    ("a", "Concentration, ΣPFAS", "Conc_PFAS10_ngL", 25.0, BLUE),
    ("b", "Concentration, PFOA", "Conc_PFOA_ngL", 6.0, BLUE),
    ("c", "Load, ΣPFAS", "Load_PFAS10_g_per_day", 0.25, ORANGE),
    ("d", "Load, PFOA", "Load_PFOA_g_per_day", 0.05, ORANGE),
]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
    "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})

# ---------------------------------------------------------------- data
df = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
ALL_X = list(pd.read_excel(TRAIN_XLSX, sheet_name="Variable_dictionary").Variable)
CAT = [c for c in ALL_X if not pd.api.types.is_numeric_dtype(df[c])]


def prep(cols, tr, te):
    """Fill missing values with the training-part median (numeric) or mode (categorical); one-hot encode."""
    a, b = df.iloc[tr][cols].copy(), df.iloc[te][cols].copy()
    for c in cols:
        fill = a[c].mode().iloc[0] if c in CAT else a[c].median()
        a[c], b[c] = a[c].fillna(fill), b[c].fillna(fill)
    cat = [c for c in cols if c in CAT]
    a, b = pd.get_dummies(a, columns=cat, dtype=float), pd.get_dummies(b, columns=cat, dtype=float)
    return a, b.reindex(columns=a.columns, fill_value=0.0)


# ---------------------------------------------------------------- ROC on held-out plants
grid = np.linspace(0, 1, 201)
curves, summary = [], []
for panel, name, col, cut, colour in MODELS:
    y = (df[col].astype(float).values > cut).astype(int)
    cols = [c for c in ALL_X if not (name.startswith("Load") and c == FLOW_PREDICTOR)]
    tprs, aucs = [], []
    for s, (tr, te) in enumerate(StratifiedShuffleSplit(N_SPLITS, test_size=0.2, random_state=SEED).split(df, y)):
        A, B = prep(cols, tr, te)
        rf = RandomForestClassifier(TREES, class_weight="balanced", n_jobs=-1, random_state=SEED + s).fit(A, y[tr])
        p = rf.predict_proba(B)[:, 1]
        fpr, tpr, _ = roc_curve(y[te], p)
        t = np.interp(grid, fpr, tpr)
        t[0] = 0.0
        tprs.append(t)
        aucs.append(roc_auc_score(y[te], p))
    tprs = np.array(tprs)
    curves.append((tprs.mean(0), tprs.std(0)))
    summary.append({"Panel": panel, "Model": name, "Cut-off": f"{cut:g} " + ("ng/L" if "Conc" in col else "g/day"),
                    "High plants": int(y.sum()), "Low plants": int(len(y) - y.sum()),
                    "Predictors": len(cols), "Test splits": N_SPLITS,
                    "AUC mean": round(float(np.mean(aucs)), 3), "AUC SD": round(float(np.std(aucs, ddof=1)), 3)})
    print(name, "AUC", round(np.mean(aucs), 3), flush=True)

# ---------------------------------------------------------------- figure (2 x 2, 120 mm wide)
fig, axes = plt.subplots(2, 2, figsize=(120 / 25.4, 115 / 25.4))
fig.subplots_adjust(left=0.13, right=0.98, top=0.95, bottom=0.10, wspace=0.30, hspace=0.38)
axes = axes.flatten()
for ax, (panel, name, col, cut, colour), (m, sd), row in zip(axes, MODELS, curves, summary):
    ax.fill_between(grid, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=colour, alpha=0.15, linewidth=0)
    ax.plot(grid, m, color=colour, linewidth=1.2)
    ax.plot([0, 1], [0, 1], color="#999999", linestyle=(0, (3, 2)), linewidth=0.7)
    ax.text(0.98, 0.04, f"AUC = {row['AUC mean']:.2f} ± {row['AUC SD']:.2f}", transform=ax.transAxes,
            ha="right", va="bottom")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_aspect("equal")
    ax.text(-0.30, 1.10, panel, transform=ax.transAxes, fontsize=LETTER, fontweight="bold", va="top")
for ax in axes[2:]:
    ax.set_xlabel("False positive rate")
for ax in axes[::2]:
    ax.set_ylabel("True positive rate")

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf")

# ---------------------------------------------------------------- source data
roc = pd.DataFrame({"False positive rate": grid})
for (panel, name, *_), (m, sd) in zip(MODELS, curves):
    roc[f"{panel} {name}: mean TPR"] = m.round(4)
    roc[f"{panel} {name}: SD TPR"] = sd.round(4)
with pd.ExcelWriter(SOURCE_XLSX, engine="openpyxl") as w:
    pd.DataFrame(summary).to_excel(w, sheet_name="AUC_summary", index=False)
    roc.to_excel(w, sheet_name="ROC_curves", index=False)
print("written", FIG_STEM + ".png")
