"""PFAS-WWTP_D01_02_FourMedianModels.py -- Train and validate the four high/low PFAS models (cut-off = pooled median).

Data   : 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx (sheet Training_data; 441 plants, EPA and California pooled).
         Data source is NOT used as a predictor or as a grouping variable.
Models : 1) Concentration, total PFAS (SigmaPFAS10)   high = > 25 ng/L
         2) Concentration, PFOA                       high = > 6 ng/L
         3) Load, total PFAS (SigmaPFAS10)            high = > 0.25 g/day
         4) Load, PFOA                                high = > 0.05 g/day
         Cut-off = pooled median rounded to a simple number (about half of the plants in each class).
Method : Random forest classifier (300 trees, balanced class weights).
         Predictors: 36 for concentration models; 35 for load models (design flow removed, because load = concentration x flow).
         Missing values: median (numeric) / mode (categorical), computed on the training part of each split only.
Validation (metrics always on plants NOT used for fitting):
         Random plants    : N_RANDOM stratified random 80/20 splits of plants (default 50)
         Leave-states-out : N_STATE splits holding out about 20% of the states, all plants of a held-out state in the test set (default 30)
Metrics: AUROC, accuracy, balanced accuracy, Cohen's kappa, sensitivity, specificity, precision, F1 (decision threshold 0.5); mean and sd over splits.
Predictor importance (random-plant splits):
         permutation importance on held-out plants = mean drop in AUROC when a predictor (or all predictors of a driver group) is shuffled
         (first N_PERM splits, N_REPEAT shuffles each); impurity importance (mean over splits; one-hot columns summed back to the original predictor).
Output : 01_Data/02_Processed/PFAS-WWTP_D01_Processed_FourMedianModels_v01.xlsx
         (README, Cutoffs, Performance, Per_split, Predictors_used, Importance_variables, Importance_driver_groups, Importance_impurity)
Run    : python PFAS-WWTP_D01_02_FourMedianModels.py      (about 10-15 minutes; N_RANDOM, N_STATE, N_PERM, N_REPEAT can be set as environment variables for a quick test)
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

warnings.filterwarnings("ignore")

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
TRAIN_XLSX = os.path.join(PROC, "PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_FourMedianModels_v01.xlsx")
N_RANDOM = int(os.environ.get("N_RANDOM", 50))
N_STATE = int(os.environ.get("N_STATE", 30))
N_PERM = int(os.environ.get("N_PERM", 20))
N_REPEAT = int(os.environ.get("N_REPEAT", 5))
SEED, TREES = 42, 300
FLOW_PREDICTOR = "Design_flow_CWNS_MGD"
MODELS = [  # name, column, unit, cut-off (rounded pooled median)
    ("Concentration, total PFAS (SigmaPFAS10)", "Conc_PFAS10_ngL", "ng/L", 25.0),
    ("Concentration, PFOA", "Conc_PFOA_ngL", "ng/L", 6.0),
    ("Load, total PFAS (SigmaPFAS10)", "Load_PFAS10_g_per_day", "g/day", 0.25),
    ("Load, PFOA", "Load_PFOA_g_per_day", "g/day", 0.05),
]
METRICS = ["AUROC", "Accuracy", "Balanced_accuracy", "Kappa", "Sensitivity", "Specificity", "Precision", "F1"]

# ---------------------------------------------------------------- data
df = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
ALL_X = list(pd.read_excel(TRAIN_XLSX, sheet_name="Variable_dictionary").Variable)
CAT = [c for c in ALL_X if not pd.api.types.is_numeric_dtype(df[c])]


def predictors(model_name):
    """36 predictors for concentration; 35 for load (no design flow)."""
    return [c for c in ALL_X if not (model_name.startswith("Load") and c == FLOW_PREDICTOR)]


def driver_group(c):
    if c in ("Population_served_2020", "Buildings_in_service_area", "Service_area_km2", FLOW_PREDICTOR):
        return "Plant size (population, buildings, service area, design flow)"
    if c.startswith("Landuse_"):
        return "Land use"
    if c.startswith("N_facilities_") or c == "Total_colocated_industrial_facilities":
        return "Industrial facilities"
    return "Treatment / plant type"


def prep(cols, tr, te):
    """Impute with training-part median/mode, one-hot encode categoricals; test columns aligned to training columns."""
    a, b = df.iloc[tr][cols].copy(), df.iloc[te][cols].copy()
    for c in cols:
        fill = a[c].mode().iloc[0] if c in CAT else a[c].median()
        a[c], b[c] = a[c].fillna(fill), b[c].fillna(fill)
    cat = [c for c in cols if c in CAT]
    a, b = pd.get_dummies(a, columns=cat, dtype=float), pd.get_dummies(b, columns=cat, dtype=float)
    return a, b.reindex(columns=a.columns, fill_value=0.0)


def one_hot_map(cols, encoded_columns):
    """Original predictor -> its encoded column(s)."""
    return {c: [k for k in encoded_columns if k == c or (c in CAT and k.startswith(c + "_"))] for c in cols}


def metrics(y, p):
    pred = (p > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"AUROC": roc_auc_score(y, p), "Accuracy": accuracy_score(y, pred),
            "Balanced_accuracy": balanced_accuracy_score(y, pred), "Kappa": cohen_kappa_score(y, pred),
            "Sensitivity": tp / (tp + fn) if tp + fn else np.nan, "Specificity": tn / (tn + fp) if tn + fp else np.nan,
            "Precision": tp / (tp + fp) if tp + fp else np.nan, "F1": f1_score(y, pred)}


def auroc_drop(rf, B, y, cols, base, rng):
    """Mean fall in held-out AUROC when the given encoded columns are shuffled together (rows permuted jointly)."""
    d = []
    for _ in range(N_REPEAT):
        Bp = B.copy()
        Bp[cols] = B[cols].values[rng.permutation(len(B))]
        d.append(base - roc_auc_score(y, rf.predict_proba(Bp)[:, 1]))
    return float(np.mean(d))


# ---------------------------------------------------------------- train and validate
rows, imp_var, imp_grp, imp_imp = [], [], [], []
for name, col, unit, cut in MODELS:
    y = (df[col].astype(float).values > cut).astype(int)
    cols = predictors(name)
    groups = sorted({driver_group(c) for c in cols})
    rng = np.random.default_rng(SEED)
    schemes = (("Random plants", StratifiedShuffleSplit(N_RANDOM, test_size=0.2, random_state=SEED).split(df, y)),
               ("Leave-states-out", GroupShuffleSplit(N_STATE, test_size=0.2, random_state=SEED).split(df, groups=df.State.values)))
    for scheme, splits in schemes:
        for s, (tr, te) in enumerate(splits):
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue
            A, B = prep(cols, tr, te)
            rf = RandomForestClassifier(TREES, class_weight="balanced", n_jobs=-1, random_state=SEED + s).fit(A, y[tr])
            p = rf.predict_proba(B)[:, 1]
            rows.append({"Model": name, "Cutoff": cut, "Unit": unit, "Validation": scheme, "Split": s,
                         "N_train": len(tr), "N_test": len(te), **metrics(y[te], p)})
            if scheme != "Random plants":
                continue
            omap = one_hot_map(cols, A.columns)
            fi = dict(zip(A.columns, rf.feature_importances_))
            for c, ks in omap.items():
                imp_imp.append({"Model": name, "Predictor": c, "Driver_group": driver_group(c), "Impurity_importance": sum(fi[k] for k in ks)})
            if s < N_PERM:
                base = roc_auc_score(y[te], p)
                for c, ks in omap.items():
                    imp_var.append({"Model": name, "Predictor": c, "Driver_group": driver_group(c), "AUROC_drop": auroc_drop(rf, B, y[te], ks, base, rng)})
                for g in groups:
                    ks = [k for c in cols if driver_group(c) == g for k in omap[c]]
                    imp_grp.append({"Model": name, "Driver_group": g, "AUROC_drop": auroc_drop(rf, B, y[te], ks, base, rng)})
    print(name, "done", flush=True)

# ---------------------------------------------------------------- summarise
order = {n: i for i, (n, *_) in enumerate(MODELS)}
res = pd.DataFrame(rows)
perf = (res.groupby(["Model", "Cutoff", "Unit", "Validation"], sort=False)
        .agg(**{"N_splits": ("AUROC", "count"), **{f"{m}_mean": (m, "mean") for m in METRICS},
                **{f"{m}_sd": (m, "std") for m in ["AUROC", "Kappa"]}})
        .round(3).reset_index())
cutoffs = pd.DataFrame([{"Model": n, "Column": c, "Unit": u, "Cutoff (rounded pooled median)": k,
                         "Exact pooled median": round(float(np.median(df[c].astype(float))), 4),
                         "Plants above cutoff": int((df[c] > k).sum()), "Plants at or below cutoff": int((df[c] <= k).sum()),
                         "N plants": len(df)} for n, c, u, k in MODELS])
iv = (pd.DataFrame(imp_var).groupby(["Model", "Predictor", "Driver_group"], sort=False).AUROC_drop
      .agg(AUROC_drop_mean="mean", AUROC_drop_sd="std").round(4).reset_index())
iv["Rank_in_model"] = iv.groupby("Model").AUROC_drop_mean.rank(ascending=False, method="min").astype(int)
iv = iv.assign(_o=iv.Model.map(order)).sort_values(["_o", "Rank_in_model"]).drop(columns="_o")
ig = (pd.DataFrame(imp_grp).groupby(["Model", "Driver_group"], sort=False).AUROC_drop
      .agg(AUROC_drop_mean="mean", AUROC_drop_sd="std").round(4).reset_index())
ii = (pd.DataFrame(imp_imp).groupby(["Model", "Predictor", "Driver_group"], sort=False).Impurity_importance
      .mean().round(4).reset_index())
ii = ii.assign(_o=ii.Model.map(order)).sort_values(["_o", "Impurity_importance"], ascending=[True, False]).drop(columns="_o")
used = pd.DataFrame([{"Model": n, "Predictor": c, "Driver_group": driver_group(c), "Type": "categorical" if c in CAT else "numeric"}
                     for n, *_ in MODELS for c in predictors(n)])
readme = pd.DataFrame({"Item": ["Script", "Purpose", "Data", "Classes", "Model", "Validation", "Metrics", "Importance", "Limits"], "Description": [
    "PFAS-WWTP_D01_02_FourMedianModels.py",
    "Predict whether a plant's effluent concentration or load of total PFAS (SigmaPFAS10) or PFOA is above the pooled median.",
    f"{len(df)} plants, EPA and California pooled; data source is not used anywhere (not as predictor, not for grouping results).",
    "High = value above the rounded pooled median (see sheet Cutoffs); roughly half of the plants in each class.",
    f"Random forest, {TREES} trees, balanced class weights; median/mode imputation fitted on the training part; load models exclude design flow (35 predictors), concentration models use 36.",
    f"Random plants: {N_RANDOM} stratified 80/20 splits of plants. Leave-states-out: {N_STATE} splits holding out ~20% of states (stricter; unseen regions). All metrics are on plants not used for fitting.",
    "AUROC = area under the ROC curve (0.5 = chance). Kappa = Cohen's kappa. Other metrics at decision threshold 0.5. Mean and sd over splits.",
    f"AUROC_drop = mean fall in held-out AUROC when a predictor (or all predictors of a driver group) is shuffled; first {N_PERM} random splits, {N_REPEAT} shuffles each. "
    "Impurity importance: one-hot columns summed back to the original predictor. Importance is not causal and is shared among correlated predictors.",
    "Load depends strongly on plant size; leave-states-out results are lower than random-split results, especially for concentration."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    cutoffs.to_excel(w, sheet_name="Cutoffs", index=False)
    perf.to_excel(w, sheet_name="Performance", index=False)
    res.round(4).to_excel(w, sheet_name="Per_split", index=False)
    used.to_excel(w, sheet_name="Predictors_used", index=False)
    iv.to_excel(w, sheet_name="Importance_variables", index=False)
    ig.to_excel(w, sheet_name="Importance_driver_groups", index=False)
    ii.to_excel(w, sheet_name="Importance_impurity", index=False)

pd.set_option("display.width", 250, "display.max_columns", 40)
print(perf[["Model", "Validation", "N_splits", "AUROC_mean", "AUROC_sd", "Accuracy_mean", "Kappa_mean"]].to_string(index=False))
print("written", OUT_XLSX)
