"""PFAS-WWTP_D01_03_NationalPrediction.py -- Apply the four high/low PFAS models to every contiguous-U.S. wastewater treatment plant.

Training : 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx (441 plants, EPA and California pooled; same plants, cut-offs and settings as PFAS-WWTP_D01_02_FourMedianModels.py).
           Each model is refitted once on ALL 441 plants (validation is in script 02; this script only predicts).
Predict  : 01_Data/02_Processed/PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx (sheet Predictors_all_plants; 15,555 CWNS plants, 48 states + DC, minus plants with missing or implausible design flow (data screening below)).
Models   : 1) Concentration, total PFAS (SigmaPFAS10)  high = > 25 ng/L        2) Concentration, PFOA  high = > 6 ng/L
           3) Load, total PFAS (SigmaPFAS10)           high = > 0.25 g/day     4) Load, PFOA           high = > 0.05 g/day
Method   : Random forest classifier, 300 trees, balanced class weights; 36 predictors (concentration) / 35 (load; no design flow).
           Missing predictors of national plants are filled with the median (numeric) / mode (categorical) of the 441 training plants.
           Predicted class = High if the predicted probability >= 0.5 (same threshold as in the validation).
Applicability: training plants are larger than typical U.S. plants, so every plant gets
           (a) Size_within_training_range = population served AND design flow both inside the 5th-95th percentile of the training plants;
           (b) N_predictors_outside_training_range = number of numeric predictors outside the training minimum-maximum.
Output   : 01_Data/02_Processed/PFAS-WWTP_D01_Processed_NationalPredictions_v02.xlsx
           README, Predictions (one row per plant), State_summary, National_summary, Training_vs_national (predictor medians), Excluded_flow (screened-out plants)
Run      : python PFAS-WWTP_D01_03_NationalPrediction.py      (about 1 minute)
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- settings (identical to PFAS-WWTP_D01_02_FourMedianModels.py)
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
NATIONAL_XLSX = os.path.join(PROC, "PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_NationalPredictions_v02.xlsx")
SEED, TREES = 42, 300
FLOW_PREDICTOR = "Design_flow_CWNS_MGD"
MODELS = [  # name, short label, column, unit, cut-off (rounded pooled median)
    ("Concentration, total PFAS (SigmaPFAS10)", "Conc_PFAS10", "Conc_PFAS10_ngL", "ng/L", 25.0),
    ("Concentration, PFOA", "Conc_PFOA", "Conc_PFOA_ngL", "ng/L", 6.0),
    ("Load, total PFAS (SigmaPFAS10)", "Load_PFAS10", "Load_PFAS10_g_per_day", "g/day", 0.25),
    ("Load, PFOA", "Load_PFOA", "Load_PFOA_g_per_day", "g/day", 0.05),
]
ID_COLS = ["CWNS_ID", "Facility_name_CWNS", "State", "County", "City", "NPDES_IDs_CWNS", "Latitude", "Longitude"]
SIZE_COLS = ["Population_served_2020", FLOW_PREDICTOR]

# ---------------------------------------------------------------- data
train = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
ALL_X = list(pd.read_excel(TRAIN_XLSX, sheet_name="Variable_dictionary").Variable)
CAT = [c for c in ALL_X if not pd.api.types.is_numeric_dtype(train[c])]
NUM = [c for c in ALL_X if c not in CAT]
nat = pd.read_excel(NATIONAL_XLSX, sheet_name="Predictors_all_plants")
# Data screening: plants whose CWNS design flow is missing, or below LOW_GPCD gallons per person served per day, have an
# unreliable flow record (e.g. collection systems or plants reporting only part of their flow) and are not analysed.
LOW_GPCD = 20.0
gpcd = nat[FLOW_PREDICTOR] * 1e6 / nat["Population_served_2020"]
bad_flow = nat[FLOW_PREDICTOR].isna() | ((nat["Population_served_2020"] > 0) & (gpcd < LOW_GPCD))
excluded = nat.loc[bad_flow, ["CWNS_ID", "Facility_name_CWNS", "State", FLOW_PREDICTOR, "Population_served_2020"]].copy()
excluded["Gallons_per_person_day"] = gpcd[bad_flow].round(2)
excluded["In_training_table"] = np.where(excluded.CWNS_ID.isin(train.CWNS_ID), "Yes", "No")
print(f"screened out {int(bad_flow.sum())} of {len(nat)} plants with missing or implausible design flow", flush=True)
nat = nat[~bad_flow].reset_index(drop=True)
missing = [c for c in ALL_X if c not in nat.columns]
assert not missing, f"predictors missing in the national table: {missing}"


def predictors(model_name):
    return [c for c in ALL_X if not (model_name.startswith("Load") and c == FLOW_PREDICTOR)]


def prep(cols, a, b):
    """Impute with training median/mode, one-hot encode; national columns aligned to training columns."""
    a, b = a[cols].copy(), b[cols].copy()
    for c in cols:
        fill = a[c].mode().iloc[0] if c in CAT else a[c].median()
        a[c], b[c] = a[c].fillna(fill), b[c].fillna(fill)
    cat = [c for c in cols if c in CAT]
    a, b = pd.get_dummies(a, columns=cat, dtype=float), pd.get_dummies(b, columns=cat, dtype=float)
    return a, b.reindex(columns=a.columns, fill_value=0.0)


# ---------------------------------------------------------------- applicability to the training data
lo = train[SIZE_COLS].quantile(0.05)
hi = train[SIZE_COLS].quantile(0.95)
size_ok = np.logical_and.reduce([nat[c].between(lo[c], hi[c]) for c in SIZE_COLS])
tmin, tmax = train[NUM].min(), train[NUM].max()
n_out = ((nat[NUM] < tmin) | (nat[NUM] > tmax)).sum(axis=1)
unseen = {c: sorted(set(nat[c].dropna()) - set(train[c].dropna())) for c in CAT}

pred = nat[ID_COLS].copy()
pred["In_training_table"] = np.where(nat.CWNS_ID.isin(train.CWNS_ID), "Yes", "No")
pred["Size_within_training_range"] = np.where(size_ok, "Yes", "No")
pred["N_predictors_outside_training_range"] = n_out.values
pred["N_missing_predictors"] = nat[ALL_X].isna().sum(axis=1).values

# ---------------------------------------------------------------- fit on all training plants, predict nationally
obs = train.set_index("CWNS_ID")
for name, short, col, unit, cut in MODELS:
    y = (train[col].astype(float).values > cut).astype(int)
    A, B = prep(predictors(name), train, nat)
    rf = RandomForestClassifier(TREES, class_weight="balanced", n_jobs=-1, random_state=SEED).fit(A, y)
    p = rf.predict_proba(B)[:, 1]
    pred[f"P_high_{short}"] = p.round(4)
    pred[f"Class_{short}"] = np.where(p >= 0.5, "High", "Low")
    o = nat.CWNS_ID.map(obs[col]) if obs.index.is_unique else nat.CWNS_ID.map(obs[~obs.index.duplicated()][col])
    pred[f"Observed_class_{short}"] = np.where(o.isna(), "", np.where(o > cut, "High", "Low"))
    print(name, "done", flush=True)

shorts = [m[1] for m in MODELS]
pred["N_models_high"] = sum((pred[f"Class_{s}"] == "High").astype(int) for s in shorts)

# ---------------------------------------------------------------- summaries
def summarise(g):
    out = {"N_plants": len(g), "N_size_within_training_range": int((g.Size_within_training_range == "Yes").sum())}
    for name, s, *_ in MODELS:
        out[f"N_high_{s}"] = int((g[f"Class_{s}"] == "High").sum())
        out[f"Pct_high_{s}"] = round(100 * out[f"N_high_{s}"] / len(g), 1)
    out["N_high_all_four"] = int((g.N_models_high == 4).sum())
    return pd.Series(out)

state = pred.groupby("State").apply(summarise).reset_index()
state["N_training_plants"] = state.State.map(train.State.value_counts()).fillna(0).astype(int)

rows = []
for subset, g in (("All plants", pred), ("Size within training range", pred[pred.Size_within_training_range == "Yes"]),
                  ("Size outside training range", pred[pred.Size_within_training_range == "No"])):
    for name, s, col, unit, cut in MODELS:
        n_hi = int((g[f"Class_{s}"] == "High").sum())
        rows.append({"Plants": subset, "Model": name, "Cutoff": cut, "Unit": unit, "N_plants": len(g), "N_predicted_high": n_hi,
                     "Pct_predicted_high": round(100 * n_hi / len(g), 1), "Mean_P_high": round(float(g[f"P_high_{s}"].mean()), 3),
                     "Pct_high_in_training_data": round(100 * float((train[col] > cut).mean()), 1)})
national = pd.DataFrame(rows)

tvn = pd.DataFrame([{"Predictor": c, "Training_median": train[c].median(), "National_median": nat[c].median(),
                     "Training_min": tmin[c], "Training_max": tmax[c], "Pct_national_outside_training_range":
                     round(100 * float(((nat[c] < tmin[c]) | (nat[c] > tmax[c])).mean()), 2)} for c in NUM])
tvn = pd.concat([tvn, pd.DataFrame([{"Predictor": c, "Training_median": "", "National_median": "",
                                     "Training_min": "", "Training_max": "",
                                     "Pct_national_outside_training_range": f"categories not in training: {u}" if u else 0}
                                    for c, u in unseen.items()])], ignore_index=True)

readme = pd.DataFrame({"Item": ["Script", "Purpose", "Training", "Prediction set", "Models", "Missing values", "Columns P_high_*",
                                "Columns Class_*", "Columns Observed_class_*", "Applicability", "Caution"], "Description": [
    "PFAS-WWTP_D01_03_NationalPrediction.py",
    "Predict, for every contiguous-U.S. CWNS plant, whether effluent concentration or load of total PFAS (SigmaPFAS10) or PFOA is above the pooled median of the training plants.",
    f"{len(train)} plants (EPA and California pooled). Same cut-offs and settings as PFAS-WWTP_D01_02_FourMedianModels.py; each model refitted once on all training plants.",
    f"{len(nat)} plants from National_predictors_all_plants.xlsx (48 states + DC; Alaska and Hawaii not covered by land-use data).",
    "; ".join(f"{n}: High = > {k} {u}" for n, _, _, u, k in MODELS) + ". Random forest, 300 trees, balanced class weights; load models without design flow.",
    "Missing predictors of national plants filled with the median (numeric) / mode (categorical) of the training plants.",
    "Predicted probability that the plant is High (0-1).",
    "High if P_high >= 0.5, otherwise Low. N_models_high = number of the four models predicting High.",
    "Observed class for plants that are in the training data (blank otherwise). These are in-sample fits, not a validation; see script 02 for validation.",
    "Size_within_training_range = Yes if population served and design flow are both within the 5th-95th percentile of the training plants. "
    "N_predictors_outside_training_range = numeric predictors outside the training minimum-maximum.",
    "Training plants are larger than the typical U.S. plant (see sheet Training_vs_national) and come from 13 states. "
    "Predictions for plants outside the training size range, and for states without training plants, are extrapolations."]})

with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    pred.to_excel(w, sheet_name="Predictions", index=False)
    state.to_excel(w, sheet_name="State_summary", index=False)
    national.to_excel(w, sheet_name="National_summary", index=False)
    tvn.to_excel(w, sheet_name="Training_vs_national", index=False)
    excluded.to_excel(w, sheet_name="Excluded_flow", index=False)

pd.set_option("display.width", 250, "display.max_columns", 30)
print(national.to_string(index=False))
print("written", OUT_XLSX)
