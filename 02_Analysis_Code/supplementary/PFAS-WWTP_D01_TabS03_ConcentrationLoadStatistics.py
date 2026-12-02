"""PFAS-WWTP_D01_TabS03_ConcentrationLoadStatistics.py -- Supplementary Table 3: descriptive statistics of effluent concentration and mass load of ΣPFAS10 and PFOA (441 training plants).

Rows: all plants, US EPA plants and California plants. Load (g/day) = concentration (ng/L) x design flow.
Input : 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx
Output: 01_Data/02_Processed/PFAS-WWTP_D01_Processed_TabS03_SourceData_v01.xlsx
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
OUT = os.path.join(PROC, "PFAS-WWTP_D01_Processed_TabS03_SourceData_v01.xlsx")
VARIABLES = [("ΣPFAS10 concentration", "ng/L", "Conc_PFAS10_ngL"), ("PFOA concentration", "ng/L", "Conc_PFOA_ngL"),
             ("ΣPFAS10 mass load", "g/day", "Load_PFAS10_g_per_day"), ("PFOA mass load", "g/day", "Load_PFOA_g_per_day")]

df = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
rows = []
for name, unit, col in VARIABLES:
    for group, g in [("All plants", df), ("US EPA", df[df.Source == "EPA"]), ("California", df[df.Source == "CA"])]:
        v = g[col].astype(float)
        rows.append({"Variable": name, "Unit": unit, "Plants": group, "n": len(v), "Min": v.min(), "Median": v.median(),
                     "Mean": v.mean(), "Max": v.max(), "SD": v.std()})
os.makedirs(os.path.dirname(OUT), exist_ok=True)
pd.DataFrame(rows).to_excel(OUT, index=False)
print("written TableS3")
