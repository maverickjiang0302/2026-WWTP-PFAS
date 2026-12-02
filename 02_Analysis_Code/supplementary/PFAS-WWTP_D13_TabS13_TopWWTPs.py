"""PFAS-WWTP_D13_TabS13_TopWWTPs.py -- Supplementary Table 13: the 20 most cost-effective high-risk WWTPs for each protection
objective in the baseline scenario (20 river km downstream, 1 km on each side of the river).

High-risk WWTPs traced on the river network are ranked by the population, community water systems, households on private wells
or cropland downstream per dollar of 20-year GAC cost, with receptors downstream of several WWTPs divided equally among them
(ranks from step 10, as in Fig. 5a, f, k, p). Design flow and population served are from the 2022 Clean Watersheds Needs
Survey (plants with missing or implausible design flow were screened out before the prediction).
Input : 01_Data/02_Processed/PFAS-WWTP_D13_Processed_TreatmentCostPriority_v05.xlsx (sheet Plants; step 10)
Output: 01_Data/02_Processed/PFAS-WWTP_D13_Processed_TabS13_SourceData_v03.xlsx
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
IN_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_TreatmentCostPriority_v05.xlsx")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_TabS13_SourceData_v03.xlsx")
OBJECTIVES = ["Population", "Water_systems", "Private_wells", "Cropland_km2"]
N_TOP = 20

p = pd.read_excel(IN_XLSX, sheet_name="Plants", dtype={"CWNS_ID": str})
p = p[p.Traced].copy()
rows = []
for obj in OBJECTIVES:
    g = p.sort_values(f"Rank_P050_{obj}").head(N_TOP)
    cum = g.Cost20_1a_MUSD.cumsum()
    for (_, r), c in zip(g.iterrows(), cum):
        rows.append({"Ranked_by": obj, "Rank": int(r[f"Rank_P050_{obj}"]), "CWNS_ID": r.CWNS_ID,
                     "Facility_name": r.Facility_name_CWNS, "State": r.State, "Design_flow_MGD": r.Flow_MGD,
                     "Population_served_2020": r.Population_served_2020, "Cost20_GAC_MUSD": round(r.Cost20_1a_MUSD, 3),
                     "Cumulative_cost_MUSD": round(c, 3), "Downstream_receptor": r[obj]})
table = pd.DataFrame(rows)
readme = pd.DataFrame({"Item": ["Script", "Ranking", "Downstream_receptor", ], "Description": [
    "PFAS-WWTP_D13_TabS13_TopWWTPs.py",
    "High-risk WWTPs (P >= 0.5) ranked by the allocated receptor per dollar of 20-year GAC cost (step 10).",
    "Receptor within 1 km of the river up to 20 river km downstream of the WWTP, before division among WWTPs "
    "(people, systems, households or km2)."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    table.to_excel(w, sheet_name="Table_S13", index=False)
print(table.groupby("Ranked_by").Cost20_GAC_MUSD.sum().round(1).to_string())
