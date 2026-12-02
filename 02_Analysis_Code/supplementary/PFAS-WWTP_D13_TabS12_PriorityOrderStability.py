"""PFAS-WWTP_D13_TabS12_PriorityOrderStability.py -- Supplementary Table 12: stability of the priority order of high-risk and
extreme-risk WWTPs, and protection lost by setting priorities with the baseline scenario, across the 920 downstream scenarios.

For each tier and receptor (excluding the baseline scenario, 20 km and 1 km):
  Spearman rho        rank correlation of the per-WWTP scores (allocated receptors per dollar) with the baseline scores,
                      across all scenarios, for a 1-km buffer (5-50 km) and for a 0.25-km buffer (5-50 km);
  Top-10% overlap     percentage of the WWTPs in the first 10% of the cost in the baseline order that are also in the first
                      10% in the scenario order;
  Protection lost     share of the receptor protected with 10% of the 20-year GAC cost in the scenario's own priority order
                      minus that in the baseline priority order (percentage points), for the receptor used for ranking.
Values are medians with minimum and maximum.
Input : 01_Data/02_Processed/PFAS-WWTP_D13_Processed_PrioritySensitivityGrid_v04.xlsx (sheets Rank_stability and
        Marked_points; step 15)
Output: 01_Data/02_Processed/PFAS-WWTP_D13_Processed_TabS12_SourceData_v02.xlsx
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
IN_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_PrioritySensitivityGrid_v04.xlsx")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_TabS12_SourceData_v02.xlsx")
RECEPTORS = ["Population", "Water_systems", "Private_wells", "Cropland_km2"]

stab = pd.read_excel(IN_XLSX, sheet_name="Rank_stability")
stab = stab[~((stab.D_km == 20) & (stab.W_km == 1))]
marks = pd.read_excel(IN_XLSX, sheet_name="Marked_points")
marks = marks[(marks.Ranked_by == marks.Receptor) & (marks.Cost_share_pct == 10) & ~((marks.D_km == 20) & (marks.W_km == 1))]


def summary(v, prefix):
    return {f"{prefix}_median": v.median(), f"{prefix}_min": v.min(), f"{prefix}_max": v.max()}


rows = []
for tier in ["P050", "P075"]:
    for rec in RECEPTORS:
        a = stab[(stab.Tier == tier) & (stab.Receptor == rec)]
        m = marks[(marks.Tier == tier) & (marks.Receptor == rec)]
        row = {"Tier": tier, "Receptor": rec}
        row.update(summary(a.Spearman_rho, "Spearman_all"))
        row.update(summary(a[a.W_km == 1].Spearman_rho, "Spearman_1km"))
        row.update(summary(a[a.W_km == 0.25].Spearman_rho, "Spearman_0.25km"))
        row.update(summary(a.Top10_overlap_pct, "Top10_overlap_pct"))
        row.update(summary(m.Loss_pp, "Protection_lost_pp"))
        rows.append(row)
table = pd.DataFrame(rows).round(3)
readme = pd.DataFrame({"Item": ["Script", "Scenarios", "Tiers"], "Description": [
    "PFAS-WWTP_D13_TabS12_PriorityOrderStability.py",
    "919 non-baseline scenarios: 5-50 river km x 0.25-5 km buffer; baseline 20 km, 1 km excluded from the summaries.",
    "P050: high-risk WWTPs (P >= 0.5); P075: extreme-risk WWTPs (P >= 0.75)."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    table.to_excel(w, sheet_name="Table_S12", index=False)
print(table[["Tier", "Receptor", "Spearman_all_median", "Top10_overlap_pct_median", "Protection_lost_pp_median"]].to_string())
