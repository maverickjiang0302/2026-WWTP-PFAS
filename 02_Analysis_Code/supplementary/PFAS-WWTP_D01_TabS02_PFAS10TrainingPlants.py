"""PFAS-WWTP_D01_TabS02_PFAS10TrainingPlants.py -- Supplementary Table 2: detection frequency and effluent concentrations of the ten PFAS in ΣPFAS10 across the 441 training plants.

Detection = value > 0 (non-detects and compounds not measured are 0, as in ΣPFAS10).
Input : 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx
Output: 01_Data/02_Processed/PFAS-WWTP_D01_Processed_TabS02_SourceData_v01.xlsx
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
TRAIN_XLSX = os.path.join(PROC, "PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx")
OUT = os.path.join(PROC, "PFAS-WWTP_D01_Processed_TabS02_SourceData_v01.xlsx")
PFAS10 = ["PFBA", "PFPeA", "PFHxA", "PFHpA", "PFOA", "PFBS", "PFHxS", "PFOS", "PFNA", "PFDA"]

df = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
rows = []
for p in PFAS10:
    v = df[f"{p}_ngL"].fillna(0)
    d = v[v > 0]
    rows.append({"PFAS compound": p, "Plants with detection (n)": len(d), "Detection frequency (%)": round(100 * len(d) / len(v), 1),
                 "Mean among detected (ng/L)": d.mean(), "Median among detected (ng/L)": d.median(), "Maximum (ng/L)": v.max()})
table = pd.DataFrame(rows).sort_values("Plants with detection (n)", ascending=False)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
table.to_excel(OUT, index=False)
print("written TableS2:", len(df), "plants")
