"""PFAS-WWTP_D01_TabS06_HighShareByState.py -- Supplementary Table 6: Share (%) of each state's plants predicted to be in the high class (predicted probability >= 0.5), four models.

Input : 01_Data/02_Processed/PFAS-WWTP_D01_Processed_NationalPredictions_v02.xlsx (sheet Predictions, written by PFAS-WWTP_D01_03_NationalPrediction.py; 15,459 plants after screening)
Output: 01_Data/02_Processed/PFAS-WWTP_D01_Processed_TabS06_SourceData_v03.xlsx
"""
import os

import pandas as pd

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
PRED_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_NationalPredictions_v02.xlsx")
OUT = os.path.join(PROC, "PFAS-WWTP_D01_Processed_TabS06_SourceData_v03.xlsx")
MODELS = [("Concentration: ΣPFAS10 (> 25 ng/L)", "Class_Conc_PFAS10"), ("Concentration: PFOA (> 6 ng/L)", "Class_Conc_PFOA"),
          ("Load: ΣPFAS10 (> 0.25 g/day)", "Class_Load_PFAS10"), ("Load: PFOA (> 0.05 g/day)", "Class_Load_PFOA")]
STATE_NAMES = {"AL": "Alabama", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado", "CT": "Connecticut",
               "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia", "ID": "Idaho", "IL": "Illinois",
               "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
               "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
               "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
               "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
               "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
               "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}

pred = pd.read_excel(PRED_XLSX, sheet_name="Predictions")
for _m in ("Conc_PFAS10", "Conc_PFOA", "Load_PFAS10", "Load_PFOA"):       # high class: predicted probability of at least 0.5
    pred[f"Class_{_m}"] = (pred[f"P_high_{_m}"] >= 0.5).map({True: "High", False: "Low"})
pred["State"] = pred.State.map(STATE_NAMES)
groups = list(pred.groupby("State")) + [("Total", pred)]
rows = []
for state, g in groups:
    row = {"State": state, "Plants": len(g)}
    for name, col in MODELS:
        high = int((g[col] == "High").sum())
        row[name] = round(100 * high / len(g), 1)
    rows.append(row)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
pd.DataFrame(rows).to_excel(OUT, index=False)
print("written TableS6:", len(rows) - 1, "states")
