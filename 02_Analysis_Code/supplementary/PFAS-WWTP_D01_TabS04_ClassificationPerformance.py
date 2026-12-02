"""PFAS-WWTP_D01_TabS04_ClassificationPerformance.py -- Supplementary Table 4: classification performance of the four high/low models on held-out plants.

Same data, cut-offs, model and splits as PFAS-WWTP_D01_02_FourMedianModels.py: random forest (300 trees, balanced class weights),
median/mode imputation from the training part; load models without design flow.
Validation: 50 stratified random 80/20 plant splits, and 30 leave-states-out splits (about 20% of states held out).
Values are mean ± SD over splits; decision threshold 0.5; TP, FN, FP, TN are mean counts per test set.
Input : 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx
Output: 01_Data/02_Processed/PFAS-WWTP_D01_Processed_TabS04_SourceData_v01.xlsx   (about 5 minutes)
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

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
TRAIN_XLSX = os.path.join(PROC, "PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx")
OUT = os.path.join(PROC, "PFAS-WWTP_D01_Processed_TabS04_SourceData_v01.xlsx")
N_RANDOM, N_STATE, SEED, TREES = 50, 30, 42, 300
MODELS = [  # outcome, compound, column, cut-off, unit
    ("Concentration", "ΣPFAS10", "Conc_PFAS10_ngL", 25.0, "ng/L"), ("Concentration", "PFOA", "Conc_PFOA_ngL", 6.0, "ng/L"),
    ("Load", "ΣPFAS10", "Load_PFAS10_g_per_day", 0.25, "g/day"), ("Load", "PFOA", "Load_PFOA_g_per_day", 0.05, "g/day")]
METRICS = ["AUC", "Accuracy", "Balanced accuracy", "Sensitivity", "Specificity", "Precision", "NPV", "F1 score", "MCC",
           "Cohen's kappa"]

df = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
ALL_X = list(pd.read_excel(TRAIN_XLSX, sheet_name="Variable_dictionary").Variable)
CAT = [c for c in ALL_X if not pd.api.types.is_numeric_dtype(df[c])]


def prep(cols, tr, te):
    a, b = df.iloc[tr][cols].copy(), df.iloc[te][cols].copy()
    for c in cols:
        fill = a[c].mode().iloc[0] if c in CAT else a[c].median()
        a[c], b[c] = a[c].fillna(fill), b[c].fillna(fill)
    cat = [c for c in cols if c in CAT]
    a, b = pd.get_dummies(a, columns=cat, dtype=float), pd.get_dummies(b, columns=cat, dtype=float)
    return a, b.reindex(columns=a.columns, fill_value=0.0)


rows = []
for outcome, compound, col, cut, unit in MODELS:
    y = (df[col].astype(float).values > cut).astype(int)
    cols = [c for c in ALL_X if not (outcome == "Load" and c == "Design_flow_CWNS_MGD")]
    schemes = (("Random plants", StratifiedShuffleSplit(N_RANDOM, test_size=0.2, random_state=SEED).split(df, y)),
               ("Leave states out", GroupShuffleSplit(N_STATE, test_size=0.2, random_state=SEED).split(df, groups=df.State.values)))
    for scheme, splits in schemes:
        res = []
        for s, (tr, te) in enumerate(splits):
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue
            A, B = prep(cols, tr, te)
            p = RandomForestClassifier(TREES, class_weight="balanced", n_jobs=-1, random_state=SEED + s).fit(A, y[tr]).predict_proba(B)[:, 1]
            pred = (p > 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
            res.append({"AUC": roc_auc_score(y[te], p), "Accuracy": accuracy_score(y[te], pred),
                        "Balanced accuracy": balanced_accuracy_score(y[te], pred),
                        "Sensitivity": tp / (tp + fn) if tp + fn else np.nan, "Specificity": tn / (tn + fp) if tn + fp else np.nan,
                        "Precision": tp / (tp + fp) if tp + fp else np.nan, "NPV": tn / (tn + fn) if tn + fn else np.nan,
                        "F1 score": f1_score(y[te], pred), "MCC": matthews_corrcoef(y[te], pred),
                        "Cohen's kappa": cohen_kappa_score(y[te], pred), "TP": tp, "FN": fn, "FP": fp, "TN": tn, "Test plants": len(te)})
        r = pd.DataFrame(res)
        row = {"Outcome": outcome, "Compound": compound, "Cutoff": f"{cut:g} {unit}", "High / low plants (n)": f"{y.sum()} / {len(y) - y.sum()}",
               "Validation": scheme, "Splits": len(r), "Test plants per split": round(r["Test plants"].mean(), 1)}
        row.update({m: f"{r[m].mean():.2f} ± {r[m].std():.2f}" for m in METRICS})
        row.update({k: round(r[k].mean(), 1) for k in ["TP", "FN", "FP", "TN"]})
        rows.append(row)
        print(compound, outcome, scheme, row["AUC"], flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
pd.DataFrame(rows).to_excel(OUT, index=False)
print("written TableS4")
