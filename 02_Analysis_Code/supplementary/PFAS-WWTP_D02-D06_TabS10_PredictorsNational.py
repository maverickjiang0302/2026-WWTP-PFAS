"""PFAS-WWTP_D02-D06_TabS10_PredictorsNational.py -- Supplementary Table 10: descriptive statistics of the 36 predictors for the 15,459 plants in the contiguous United States.

Missing values are filled as in the models: median (numeric) or mode (categorical) of the 441 training plants.
Numeric predictors: mean, SD, minimum, median, maximum. Categorical predictors: number of plants (%) in each category.
Input : 01_Data/02_Processed/PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx (sheet Predictors_all_plants); training medians/modes from Training_data_EPA_CA.xlsx
Output: 01_Data/02_Processed/PFAS-WWTP_D02-D06_Processed_TabS10_SourceData_v02.xlsx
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
NAT_XLSX = os.path.join(PROC, "PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx")
OUT = os.path.join(PROC, "PFAS-WWTP_D02-D06_Processed_TabS10_SourceData_v02.xlsx")
CATEGORY_LABEL = {"Disinfection_any": {"Yes": "Disinfected", "No": "Not disinfected"},
                  "Is_upstream_conveyance_plant": {"No": "No reported transfer", "Yes": "Another facility or system"}}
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

train = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
df = pd.read_excel(NAT_XLSX, sheet_name="Predictors_all_plants")
# data screening as in step 03: plants with a missing CWNS design flow, or a design flow below 20 gallons per person served per day, are not analysed
df = df[~(df.Design_flow_CWNS_MGD.isna() | ((df.Population_served_2020 > 0) & (df.Design_flow_CWNS_MGD * 1e6 / df.Population_served_2020 < 20)))].reset_index(drop=True)
rows = []
for group, items in GROUPS:
    rows.append({"Variable": group, "Unit": "", "Mean": "", "SD": "", "Min": "", "Median": "", "Max": ""})
    for var, name, unit in items:
        if pd.api.types.is_numeric_dtype(train[var]):
            v = df[var].astype(float).fillna(train[var].median())
            rows.append({"Variable": name, "Unit": unit, "Mean": v.mean(), "SD": v.std(), "Min": v.min(), "Median": v.median(), "Max": v.max()})
        else:
            v = df[var].fillna(train[var].mode().iloc[0])
            rows.append({"Variable": name, "Unit": "Category", "Mean": "", "SD": "", "Min": "", "Median": "", "Max": ""})
            for value, k in v.value_counts().items():
                rows.append({"Variable": "   " + CATEGORY_LABEL.get(var, {}).get(value, value), "Unit": "Plants (%)",
                             "Mean": f"{k:,} ({100 * k / len(v):.1f}%)", "SD": "", "Min": "", "Median": "", "Max": ""})
os.makedirs(os.path.dirname(OUT), exist_ok=True)
pd.DataFrame(rows).to_excel(OUT, index=False)
print("written Supplementary Table 10:", len(df), "plants")
