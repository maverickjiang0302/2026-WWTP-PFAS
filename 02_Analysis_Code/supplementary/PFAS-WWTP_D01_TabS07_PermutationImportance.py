"""PFAS-WWTP_D01_TabS07_PermutationImportance.py -- Supplementary Table 7: permutation importance of all predictors in the four high/low models.

AUC decrease = mean fall in held-out AUC when the predictor is shuffled (first 20 random 80/20 splits, 5 shuffles each),
from PFAS-WWTP_D01_02_FourMedianModels.py. Share (%) = AUC decrease / sum of the positive AUC decreases of the model x 100
(negative decreases set to 0). Mean AUC = mean held-out AUC over the 50 random splits.
Input : 01_Data/02_Processed/PFAS-WWTP_D01_Processed_FourMedianModels_v01.xlsx (sheets Importance_variables, Performance)
Output: 01_Data/02_Processed/PFAS-WWTP_D01_Processed_TabS07_SourceData_v01.xlsx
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
MODEL_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_FourMedianModels_v01.xlsx")
OUT = os.path.join(PROC, "PFAS-WWTP_D01_Processed_TabS07_SourceData_v01.xlsx")
MODELS = [("Concentration, total PFAS (SigmaPFAS10)", "Concentration ΣPFAS10 (> 25 ng/L)"),
          ("Concentration, PFOA", "Concentration PFOA (> 6 ng/L)"),
          ("Load, total PFAS (SigmaPFAS10)", "Load ΣPFAS10 (> 0.25 g/day)"), ("Load, PFOA", "Load PFOA (> 0.05 g/day)")]
GROUPS = [  # group, [(variable, name used in the paper, unit)]
    ("Potential PFAS source facilities (number of facilities within the service area)", [
        ("Total_colocated_industrial_facilities", "Total number of facilities", "Count"), ("N_facilities_Airports", "Airports", "Count"),
        ("N_facilities_Cement_Mfg", "Cement manufacturing", "Count"), ("N_facilities_Airports_Part_139", "Certificated commercial airports", "Count"),
        ("N_facilities_Chemical_Mfg", "Chemical manufacturing", "Count"), ("N_facilities_Cleaning_Product_Mfg", "Cleaning product manufacturing", "Count"),
        ("N_facilities_Consumer_Products", "Consumer products", "Count"), ("N_facilities_Electronics_Industry", "Electronics", "Count"),
        ("N_facilities_Fire_Protection", "Fire protection", "Count"), ("N_facilities_Fire_Training", "Fire training", "Count"),
        ("N_facilities_Furniture_and_Carpet", "Furniture and carpet", "Count"), ("N_facilities_Glass_Products", "Glass products", "Count"),
        ("N_facilities_Industrial_Gas", "Industrial gas", "Count"), ("N_facilities_Metal_Coating", "Metal coating", "Count"),
        ("N_facilities_Metal_Machinery_Mfg", "Metal machinery manufacturing", "Count"), ("N_facilities_Mining_and_Refining", "Mining and refining", "Count"),
        ("N_facilities_National_Defense", "National defense", "Count"), ("N_facilities_Oil_and_Gas", "Oil and gas", "Count"),
        ("N_facilities_Paints_and_Coatings", "Paints and coatings", "Count"), ("N_facilities_Paper_Mills_and_Products", "Paper mills and products", "Count"),
        ("N_facilities_Petroleum", "Petroleum", "Count"), ("N_facilities_Plastics_and_Resins", "Plastics and resins", "Count"),
        ("N_facilities_Printing", "Printing", "Count"), ("N_facilities_Textiles_and_Leather", "Textiles and leather", "Count"),
        ("N_facilities_Waste_Management", "Waste management", "Count")]),
    ("Wastewater treatment plant characteristics", [
        ("Design_flow_CWNS_MGD", "Wastewater flow", "Million gallons per day"), ("Effluent_treatment_level", "Wastewater treatment level", ""),
        ("Disinfection_any", "Disinfection status", ""), ("Is_upstream_conveyance_plant", "Effluent destination", "")]),
    ("Sewershed sociodemographic characteristics", [
        ("Service_area_km2", "Service area", "km²"), ("Population_served_2020", "Served population", "People"),
        ("Buildings_in_service_area", "Buildings within service area", "Count")]),
    ("Land use", [
        ("Landuse_developed_pct", "Developed land", "%"), ("Landuse_agriculture_pct", "Agricultural land", "%"),
        ("Landuse_wetland_pct", "Wetland", "%"), ("Landuse_water_pct", "Open water", "%")]),
]

imp = pd.read_excel(MODEL_XLSX, sheet_name="Importance_variables")
perf = pd.read_excel(MODEL_XLSX, sheet_name="Performance")
perf = perf[perf.Validation == "Random plants"].set_index("Model")
rows = [{"Group": "", "Variable": "Number of predictors in the model",
          **{f"{label}: AUC decrease": int((imp.Model == m).sum()) for m, label in MODELS}},
        {"Group": "", "Variable": "Mean AUC (held-out plants)", **{f"{label}: AUC decrease": round(perf.loc[m, "AUROC_mean"], 3) for m, label in MODELS}}]
for group, items in GROUPS:
    for var, name, unit in items:
        row = {"Group": group, "Variable": name}
        for m, label in MODELS:
            g = imp[imp.Model == m].set_index("Predictor")
            total = g.AUROC_drop_mean.clip(lower=0).sum()
            if var in g.index:
                d = g.loc[var, "AUROC_drop_mean"]
                row[f"{label}: AUC decrease"] = round(d, 4)
                row[f"{label}: Share (%)"] = round(100 * max(d, 0) / total, 1)
            else:
                row[f"{label}: AUC decrease"] = "–"
                row[f"{label}: Share (%)"] = "–"
        rows.append(row)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
columns = ["Group", "Variable"] + [f"{label}: {k}" for _, label in MODELS for k in ("AUC decrease", "Share (%)")]
pd.DataFrame(rows).reindex(columns=columns).to_excel(OUT, index=False)
print("written TableS7")
