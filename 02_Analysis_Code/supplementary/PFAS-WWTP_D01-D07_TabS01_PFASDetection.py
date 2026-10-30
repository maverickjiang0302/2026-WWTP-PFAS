"""PFAS-WWTP_D01-D07_TabS01_PFASDetection.py -- Supplementary Table 1: detection frequency and concentrations of all PFAS
measured in WWTP effluent across the 620 WWTPs with effluent PFAS data (407 from the US EPA PFAS Analytic Tools and 213
California sites from the WWTP-PFAS-CA database), pooled without distinguishing the data source.

One value per WWTP and compound:
  US EPA     latest sampling year of the facility; acid and salt forms of the same compound merged
             (mean if both reported); mg/L converted to ng/L (x 1e6).
  California latest sampling year of the site; mean of that year's samples (ng/L).
Non-detects and compounds not measured by a data source count as 0 (as for the response variables), so detection frequency is
relative to all 620 WWTPs. Compounds are matched by abbreviation; † marks the ten PFAS of ΣPFAS.
Input : 01_Data/02_Processed/PFAS-WWTP_D01_Processed_EPA_POTW_PFAS_Clean_v02.xlsx (sheet Effluent)
        01_Data/01_Raw/PFAS-WWTP_D07_California/WWTP-PFAS-CA.csv
Output: 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TabS01_SourceData_v02.xlsx
"""
import os

import numpy as np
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
RAW = os.path.join(PROJ, "01_Data", "01_Raw")
PROC = os.path.join(PROJ, "01_Data", "02_Processed")
EPA_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_EPA_POTW_PFAS_Clean_v02.xlsx")
CA_CSV = os.path.join(RAW, "PFAS-WWTP_D07_California", "WWTP-PFAS-CA.csv")
OUT = os.path.join(PROC, "PFAS-WWTP_D01-D07_Processed_TabS01_SourceData_v02.xlsx")
PFAS10 = ["PFBA", "PFPeA", "PFHxA", "PFHpA", "PFOA", "PFBS", "PFHxS", "PFOS", "PFNA", "PFDA"]

# ---------------------------------------------------------------- US EPA: one row per facility
SALT_TO_ACID = {
    "Perfluorobutane Sulfonate": "Perfluorobutanesulfonic acid (PFBS)",
    "Perfluorohexane Sulfonate": "Perfluorohexanesulfonic acid (PFHxS)",
    "Perfluorooctanesulfonate": "Perfluorooctanesulfonic acid (PFOS)",
    "Perfluorodecane Sulfonate": "Perfluorodecanesulfonic acid (PFDS)",
    "Perfluoroheptane Sulfonate": "Perfluoroheptanesulfonic acid (PFHpS)",
    "Potassium 11-chloroeicosafluoro-3-oxaundecane-1-sulfonate": "11-Chloroeicosafluoro-3-oxaundecane-1-sulfonic acid (11Cl-PF3OUdS)",
}
NOT_COMPOUNDS = ["PER-AND POLYFLUOROALKYL SUBSTANCES", "PFAS Sum", "Total PFOA and PFOS"]
NO_ABBREVIATION = {"10:2 Fluorotelomer Acrylate": "10:2 FTAC", "10:2 Fluorotelomer Alcohol": "10:2 FTOH",
                   "8:2 Fluorotelomer Alcohol": "8:2 FTOH", "Perfluoro-2-methoxypropanoic acid": "PFMOPrA",
                   "Potassium 9-chlorohexadecafluoro-3-oxanonane-1-sulfonate": "9Cl-PF3ONS"}

raw = pd.read_excel(EPA_XLSX, sheet_name="Effluent")
for salt, acid in SALT_TO_ACID.items():
    both = raw[acid].notna() & raw[salt].notna()
    raw.loc[both, acid] = raw.loc[both, [acid, salt]].mean(axis=1)
    raw[acid] = raw[acid].fillna(raw[salt])
compounds = [c for c in raw.columns[15:] if c not in NOT_COMPOUNDS and c not in SALT_TO_ACID]
abbr = {c: NO_ABBREVIATION.get(c, c[c.rfind("(") + 1:-1] if "(" in c else c) for c in compounds}
latest = raw.loc[raw.groupby("NPDES_ID")["Year"].idxmax()]     # latest sampling year of each facility
epa = (latest[compounds].fillna(0) * 1e6).rename(columns=abbr)
epa.index = "EPA_" + latest["NPDES_ID"].astype(str).values

# ---------------------------------------------------------------- California: one row per site
CA_TO_ABBR = {"PFTA": "PFTeDA", "FOSA": "PFOSA", "MeFOSA": "NMeFOSA", "EtFOSA": "NEtFOSA", "MeFOSE": "NMeFOSE",
              "EtFOSE": "NEtFOSE", "HFPO_DA": "HFPO-DA", "ClPF3OUDS_11": "11Cl-PF3OUdS", "ClPF3ONS_9": "9Cl-PF3ONS",
              "FTCA_33": "3:3 FTCA", "FTCA_53": "5:3 FTCA", "FTCA_73": "7:3 FTCA", "FTS_42": "4:2 FTS", "FTS_62": "6:2 FTS",
              "FTS_82": "8:2 FTS", "FTS_102": "10:2 FTS"}
ca = pd.read_csv(CA_CSV, low_memory=False)
ca_cols = [c for c in ca.columns if c.endswith("_EFF")][:39]                  # the 39 PFAS (other _EFF columns are not PFAS)
ca_last = ca[ca.Year == ca.groupby("Global_ID")["Year"].transform("max")]
cal = ca_last.groupby("Global_ID")[ca_cols].mean().fillna(0)
cal.columns = [CA_TO_ABBR.get(c[:-4], c[:-4]) for c in ca_cols]
cal.index = "CA_" + cal.index.astype(str)

# ---------------------------------------------------------------- pooled table
allv = pd.concat([epa, cal], axis=0).fillna(0)                           # compounds not measured by a source count as 0
n = len(allv)
rows = []
for c in allv.columns:
    v = allv[c]
    d = v[v > 0]
    rows.append({"PFAS compound": c + (" †" if c in PFAS10 else ""), "WWTPs with detection": len(d),
                 "Detection frequency (%)": round(100 * len(d) / n, 1),
                 "All WWTPs: mean (ng/L)": v.mean(), "All WWTPs: median (ng/L)": v.median(),
                 "WWTPs with detection: mean (ng/L)": d.mean() if len(d) else np.nan,
                 "WWTPs with detection: median (ng/L)": d.median() if len(d) else np.nan,
                 "Maximum (ng/L)": v.max()})
table = pd.DataFrame(rows).sort_values(["WWTPs with detection", "PFAS compound"], ascending=[False, True])
with pd.ExcelWriter(OUT, engine="openpyxl") as w:
    table.to_excel(w, sheet_name="TableS1", index=False)
    pd.DataFrame({"Item": ["WWTPs", "US EPA facilities", "California sites", "Compounds"],
                  "Value": [n, len(epa), len(cal), allv.shape[1]]}).to_excel(w, sheet_name="README", index=False)
print(f"written TableS1: {allv.shape[1]} compounds, {n} WWTPs ({len(epa)} EPA + {len(cal)} California)")
print(table.head(14).to_string(index=False))
print("EPA years used:", latest["Year"].min(), "-", latest["Year"].max(), "| CA years:", ca_last.Year.min(), "-", ca_last.Year.max())
