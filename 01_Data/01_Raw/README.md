# Raw data

The raw datasets are public and are not stored in this repository. Download each one into the folder given below (one
folder per dataset ID, `D##`); the scripts read these exact folder and file names.

| ID | Dataset | Source | Folder and files expected | Used by |
|---|---|---|---|---|
| D01 | US EPA effluent PFAS of publicly owned treatment works | EPA PFAS Analytic Tools, https://echo.epa.gov/trends/pfas-tools | provided as `02_Processed/PFAS-WWTP_D01_Processed_EPA_POTW_PFAS_Clean_v02.xlsx` and in the training table | Supplementary Table 1 |
| D02 | Clean Watersheds Needs Survey 2022 | US EPA, https://www.epa.gov/cwns | `PFAS-WWTP_D02_CWNS2022/2022CWNS_NATIONAL_Sept2026/DISCHARGES.csv` (national data download) | step 04 |
| D03 | National Sewershed Dataset v1.1 | US EPA, https://www.epa.gov/cwns/sewersheds | `PFAS-WWTP_D03_SewerNetwork/Current Release/V_1_1.gpkg` | Supplementary Fig. 12 |
| D04 | Potential PFAS source facilities | EPA PFAS Analytic Tools (facilities in industries that may be handling PFAS), https://echo.epa.gov/trends/pfas-tools | `PFAS-WWTP_D04_CorporateFacilities/PFAS-WWTP_D04_PFASAnalyticTools_Facilities.xlsx` (export saved under this name) | Supplementary Figs. 11-12 |
| D07 | California WWTP effluent PFAS (WWTP-PFAS-CA) | Dong et al. 2025, *J. Hazard. Mater.* 492, 138090; compiled from the State Water Resources Control Board GeoTracker, https://geotracker.waterboards.ca.gov | `PFAS-WWTP_D07_California/WWTP-PFAS-CA.csv` | Supplementary Table 1 |
| D09 | HydroRIVERS v1.0, North America | https://www.hydrosheds.org/products/hydrorivers | `PFAS-WWTP_D09_HydroRIVERS/<any subfolder>/HydroRIVERS_v10_na.shp` (with .dbf) | steps 04-15, Fig. 2 |
| D10 | 2020 Census blocks | TIGER/Line TABBLOCK20, https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/ | downloaded by step 05a into `PFAS-WWTP_D10_Census/Census blocks/` | steps 05-15 |
| D10 | American Community Survey 2019-2023 5-year estimates, tables B01001, B03002 and B19013 (block groups) | US Census Bureau, https://data.census.gov (table-based summary file) | `PFAS-WWTP_D10_Census/acsdt5y2023-b01001.dat.txt`, `-b03002.dat.txt`, `-b19013.dat.txt` | steps 09, 13 |
| D11 | Safe Drinking Water Information System, public water systems | EPA ECHO SDWA download, https://echo.epa.gov/tools/data-downloads | `PFAS-WWTP_D11_DrinkingWater/SDWA_PUB_WATER_SYSTEMS.csv` | steps 06-15 |
| D11 | Community Water System Service Area Boundaries v3.0 | US EPA, https://www.epa.gov/ground-water-and-drinking-water/community-water-system-service-area-boundaries | `PFAS-WWTP_D11_DrinkingWater/3_0/Census_Tables/Blocks_V_3_0.csv` | steps 06-15 |
| D12 | Cropland Data Layer 2025 (30 m) | USDA NASS, https://www.nass.usda.gov/Research_and_Science/Cropland/Release/ | `PFAS-WWTP_D12_CDL2025/2025_30m_cdls.tif` | step 07a |
| D13 | PFAS treatment cost curves for municipal wastewater | Barr Engineering Co. & Hazen and Sawyer (2023) for the Minnesota Pollution Control Agency, https://www.pca.state.mn.us/sites/default/files/c-pfc1-26.pdf | values typed into step 10 (Appendix E and Tables 11-1 and 11-2 of the report) | step 10, Fig. 4, Supplementary Fig. 14 |
| D15 | Estimated domestic water sources, 2020 census blocks (private wells) | US EPA ORD, https://github.com/USEPA/ORD_Water_Source_2020 (file `outputs/Well_Estimates_2020_Blocks.csv`); method in Murray et al. 2025, *Water Res.* 276, 123171 | `PFAS-WWTP_D15_PrivateWells/Well_Estimates_2020_Blocks.csv` | steps 06b, 10, 13, 15 |

Datasets D05 (ICIS-NPDES permits, design flow) and D06 (National Land Cover Database 2019, land use in sewersheds) are used
only in assembling the provided training and national predictor tables, so no download is needed to run the code.
The state boundaries used for maps and for the land test in step 04 are provided in `01_Data/03_Reference`.
