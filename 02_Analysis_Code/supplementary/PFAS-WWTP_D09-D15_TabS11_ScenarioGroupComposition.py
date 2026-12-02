"""PFAS-WWTP_D09-D15_TabS11_ScenarioGroupComposition.py -- Supplementary Table 11: composition of the populations, community
water systems, households on private wells and cropland downstream of high-risk and extreme-risk WWTPs across the 920
downstream scenarios (D = 5-50 river km x W = 0.25-5 km on each side of the river).

For each group: share in the contiguous United States, share in the baseline scenario (20 km, 1 km), minimum-maximum share
across the 920 scenarios, and percentage of scenarios in which the group is over- or under-represented relative to its US
share in the same direction as in the baseline scenario.
Input : 01_Data/02_Processed/PFAS-WWTP_D09-D15_Processed_ScenarioGroupsGrid_v03.xlsx (sheet Summary; step 13)
Output: 01_Data/02_Processed/PFAS-WWTP_D09-D15_Processed_TabS11_SourceData_v02.xlsx
"""
import os

import pandas as pd


def project_root(path):
    """Project folder: environment variable PFAS_WWTP_PROJECT if set, otherwise the first folder above this script that
    contains 01_Data."""
    if os.environ.get("PFAS_WWTP_PROJECT"):
        return os.environ["PFAS_WWTP_PROJECT"]
    p = os.path.dirname(os.path.abspath(path))
    while not os.path.isdir(os.path.join(p, "01_Data")):
        if os.path.dirname(p) == p:
            raise FileNotFoundError("project folder with 01_Data not found above " + path)
        p = os.path.dirname(p)
    return p


PROJ = project_root(__file__)
PROC = os.path.join(PROJ, "01_Data", "02_Processed")
IN_XLSX = os.path.join(PROC, "PFAS-WWTP_D09-D15_Processed_ScenarioGroupsGrid_v03.xlsx")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D09-D15_Processed_TabS11_SourceData_v02.xlsx")
COLS = ["Baseline_share_pct", "Min_share_pct", "Max_share_pct", "Same_direction_pct"]

s = pd.read_excel(IN_XLSX, sheet_name="Summary")
hi = s[s.Tier == "P050"].set_index(["Category", "Group"])
ex = s[s.Tier == "P075"].set_index(["Category", "Group"])
table = hi[["US_share_pct"] + COLS].rename(columns={c: "High_risk_" + c for c in COLS})
table = table.join(ex[COLS].rename(columns={c: "Extreme_risk_" + c for c in COLS})).reset_index()
table[[c for c in table.columns if c.endswith("_pct")]] = table[[c for c in table.columns if c.endswith("_pct")]].round(1)
readme = pd.DataFrame({"Item": ["Script", "Scenarios", "Tiers", "Same direction"], "Description": [
    "PFAS-WWTP_D09-D15_TabS11_ScenarioGroupComposition.py",
    "920 scenarios: downstream distance 5-50 river km (1-km steps) x buffer width 0.25-5 km (0.25-km steps); baseline 20 km, 1 km.",
    "High risk: predicted probability of high SigmaPFAS load >= 0.5; extreme risk: >= 0.75.",
    "Percentage of scenarios in which the group is over- or under-represented relative to its US share in the same direction "
    "as in the baseline scenario."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    table.to_excel(w, sheet_name="Table_S11", index=False)
print("written", OUT_XLSX, len(table), "groups")
