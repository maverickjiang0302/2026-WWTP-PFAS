# PFAS-WWTP

Code for the manuscript

> Su, W., Chen, M. & Jiang, D. *Disparities in potential exposure to wastewater-derived PFAS and returns on mitigation
> investments in the United States* (submitted to *Nature Sustainability*).

The code (1) trains random forest models on effluent PFAS data from 441 wastewater treatment plants (WWTPs) and predicts
the probability that each of 15,459 WWTPs in the contiguous United States (the 15,555 WWTPs of the 2022 Clean Watersheds
Needs Survey after the data screening described below) discharges high concentrations and loads of ΣPFAS and PFOA; (2) traces the rivers downstream of high-risk WWTPs and counts the population, community water systems,
households on private wells and cropland along them, including their composition by group and its sensitivity to the
downstream distance and buffer width; and (3) estimates the cost of treating the effluent of these WWTPs and how unequally
this cost translates into downstream protection.

## Repository layout

```
PFAS-WWTP/
├── 01_Data/
│   ├── 01_Raw/            public raw data, downloaded by the user (see 01_Data/01_Raw/README.md)
│   ├── 02_Processed/      provided input tables (3 files) + all files written by the scripts
│   └── 03_Reference/      state boundaries (us_states_boundaries.geojson)
├── 02_Analysis_Code/
│   ├── analysis/          analysis steps, run in step order
│   ├── figures/           one script per main-text figure (Figs. 1-5)
│   └── supplementary/     one script per Supplementary Figure (1-15) or Table (1-13)
└── 04_Figures/            figures written by the scripts (.png, .pdf)
```

Every script finds the project folder by walking up from its own location to the first folder that contains `01_Data`,
so the repository can be run as cloned. To keep the data elsewhere, set the environment variable `PFAS_WWTP_PROJECT` to
the folder that contains `01_Data` and `04_Figures`.

File names follow `PFAS-WWTP_D##_<step or figure>_<Description>.py`, where `D##` identifies the datasets a script uses
(listed in `01_Data/01_Raw/README.md`). Outputs are written to `01_Data/02_Processed` (processed data, figure source data
and table values) and `04_Figures` (figures).

## Installation

Python 3.10 or later:

```
pip install -r requirements.txt
```

`rasterio` is needed only for step 07a (aggregating the 30-m Cropland Data Layer). The code was tested with Python 3.13,
numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9, matplotlib 3.11 and openpyxl 3.1.

## Data

All data are public. Three input tables are provided in `01_Data/02_Processed`:

| File | Content |
|---|---|
| `PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx` | 441 training WWTPs (305 from the US EPA PFAS Analytic Tools, 136 from the California WWTP-PFAS-CA database): effluent ΣPFAS and PFOA concentrations and loads, and the 36 predictors; with a variable dictionary |
| `PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx` | the 36 predictors for the 15,555 WWTPs of the 2022 Clean Watersheds Needs Survey (CWNS) in the contiguous United States; with a variable dictionary. Plants with an unreliable design flow are removed in step 03 (see Data screening) |
| `PFAS-WWTP_D01_Processed_EPA_POTW_PFAS_Clean_v02.xlsx` | effluent PFAS concentrations of publicly owned treatment works from the US EPA PFAS Analytic Tools (used for Supplementary Table 1) |

The training and national predictor tables were assembled from the EPA PFAS Analytic Tools, the WWTP-PFAS-CA database,
the 2022 CWNS, the EPA National Sewershed Dataset, ICIS-NPDES permits and the National Land Cover Database 2019, as
described in Methods. The remaining raw datasets (river network, census, drinking water systems, private wells, cropland,
WWTP discharges and source facilities) are downloaded from their public sources; `01_Data/01_Raw/README.md` lists the
source, file names and folder of each.

## Data screening

Before prediction, step 03 removes WWTPs whose CWNS design flow is missing or, for plants with a served population above
zero, below 20 gallons per person served per day (96 of 15,555 WWTPs), because their flow record is incomplete (for example
collection systems or plants reporting only part of their flow). The removed plants are listed in sheet `Excluded_flow` of
`PFAS-WWTP_D01_Processed_NationalPredictions_v02.xlsx`. The design flow is a predictor and the basis of the treatment cost, so
all later steps, figures and tables use the 15,459 retained plants. The four models are trained on the 441 plants as before; the
predicted probabilities of the retained plants are unchanged by the screening. The scripts that describe the national
predictor table (Supplementary Figs. 8-10 and 12, Supplementary Table 10) apply the same rule when they read it.

## Running the analysis

Run the analysis steps in this order from `02_Analysis_Code/analysis` (`python <script>`). Figure and table scripts can be
run in any order once the files they read exist.

| Step | Script | Main output (`01_Data/02_Processed`) | Time (approx.) |
|---|---|---|---|
| 02 | `PFAS-WWTP_D01_02_FourMedianModels.py` | four high/low random forest models: validation (random and leave-states-out splits), permutation importance | 15-25 min |
| 03 | `PFAS-WWTP_D01_03_NationalPrediction.py` | data screening (sheet `Excluded_flow`) and predicted probability of high ΣPFAS/PFOA concentration and load for the 15,459 retained WWTPs | 1 min |
| 04 | `PFAS-WWTP_D09_04_DownstreamReaches.py` | HydroRIVERS reaches downstream of WWTPs with P(high ΣPFAS load) ≥ 0.5, with river distance | 5 min |
| 05a | `PFAS-WWTP_D10_05a_GetCensusBlocks.py` | 2020 Census block population and location (downloads TIGER/Line, 2-4 GB) | 30-60 min |
| 05 | `PFAS-WWTP_D10_05_PopulationDownstream.py` | population within 0.25-5 km of the affected rivers, 0-50 km downstream | 10 min |
| 06 | `PFAS-WWTP_D11_06_DrinkingWaterDownstream.py` | surface-water community water systems whose service area lies within the buffer | 10 min |
| 06b | `PFAS-WWTP_D15_06b_PrivateWellsDownstream.py` | households on private wells within the buffer | 5 min |
| 07a | `PFAS-WWTP_D12_07a_AggregateCDL.py` | Cropland Data Layer 2025 aggregated to 300-m cells by crop class (needs rasterio) | 15-40 min |
| 07 | `PFAS-WWTP_D12_07_CroplandDownstream.py` | cropland within the buffer | 5 min |
| 09 | `PFAS-WWTP_D09-D12_09_BaselineD20W1.py` | baseline scenario (20 km downstream, 1 km buffer) by population, water-system and crop group | 3 min |
| 10 | `PFAS-WWTP_D13_10_TreatmentCost.py` | 20-year treatment cost of four technologies by WWTP and state; priority orders and cost-effectiveness curves | 2 min |
| 13 | `PFAS-WWTP_D09-D15_13_ScenarioGroupsGrid.py` | group composition for 920 scenarios (5-50 km × 0.25-5 km) | 30 min |
| 15 | `PFAS-WWTP_D13_15_PrioritySensitivityGrid.py` | cost-effectiveness curves and priority-order stability for the 920 scenarios | 40 min |

In step 04 the distance along the river is counted from the outfall: for the reach that receives a WWTP, only the part below
the outfall is counted. Steps 13 and 15 need about 6 GB of memory. Random seeds are fixed (`SEED = 42`), so the models and predictions are
reproducible.

## Figures and tables

| Item | Script |
|---|---|
| Fig. 1 | `figures/PFAS-WWTP_D01_Fig01_NationalPredictionProbability.py` |
| Fig. 2 | `figures/PFAS-WWTP_D09-D15_Fig02_DownstreamExposure.py` |
| Fig. 3 | `figures/PFAS-WWTP_D09-D15_Fig03_ScenarioGroupShares.py` |
| Fig. 4 | `figures/PFAS-WWTP_D13_Fig04_TreatmentCost.py` |
| Fig. 5 | `figures/PFAS-WWTP_D13_Fig05_MitigationPriority.py` |
| Supplementary Fig. 1 | `supplementary/PFAS-WWTP_D01_FigS01_MeasuredPFASTrainingPlants.py` |
| Supplementary Fig. 2 | `supplementary/PFAS-WWTP_D01_FigS02_ROCCurves.py` |
| Supplementary Fig. 3 | `supplementary/PFAS-WWTP_D01_FigS03_PredictorImportance.py` |
| Supplementary Figs. 4-7 | `supplementary/PFAS-WWTP_D01_FigS04_PartialDependenceConcPFAS.py`, `..._FigS05_PartialDependenceConcPFOA.py`, `..._FigS06_PartialDependenceLoadPFAS.py`, `..._FigS07_PartialDependenceLoadPFOA.py` |
| Supplementary Fig. 8 | `supplementary/PFAS-WWTP_D02-D06_FigS08_SewershedSociodemographics.py` |
| Supplementary Fig. 9 | `supplementary/PFAS-WWTP_D02_FigS09_PlantCharacteristics.py` |
| Supplementary Fig. 10 | `supplementary/PFAS-WWTP_D06_FigS10_SewershedLandUse.py` |
| Supplementary Fig. 11 | `supplementary/PFAS-WWTP_D04_FigS11_PFASSourceFacilities.py` |
| Supplementary Fig. 12 | `supplementary/PFAS-WWTP_D03-D04_FigS12_SourceFacilitiesInSewersheds.py` |
| Supplementary Fig. 13 | `supplementary/PFAS-WWTP_D01_FigS13_PredictorCorrelations.py` |
| Supplementary Fig. 14 | `supplementary/PFAS-WWTP_D13_FigS14_TreatmentCostCurves.py` |
| Supplementary Fig. 15 | `supplementary/PFAS-WWTP_D09-D15_FigS15_BaselineGroups.py` |
| Supplementary Table 1 | `supplementary/PFAS-WWTP_D01-D07_TabS01_PFASDetection.py` |
| Supplementary Tables 2-7 | `supplementary/PFAS-WWTP_D01_TabS02_PFAS10TrainingPlants.py` to `..._TabS07_PermutationImportance.py` |
| Supplementary Table 8 | group definitions (no computation; the groups are defined in steps 09 and 13) |
| Supplementary Table 9 | `supplementary/PFAS-WWTP_D01-D07_TabS09_PredictorsTrainingPlants.py` |
| Supplementary Table 10 | `supplementary/PFAS-WWTP_D02-D06_TabS10_PredictorsNational.py` |
| Supplementary Table 11 | `supplementary/PFAS-WWTP_D09-D15_TabS11_ScenarioGroupComposition.py` |
| Supplementary Table 12 | `supplementary/PFAS-WWTP_D13_TabS12_PriorityOrderStability.py` |
| Supplementary Table 13 | `supplementary/PFAS-WWTP_D13_TabS13_TopWWTPs.py` |

Each script describes its inputs, method and outputs in its header. Figure scripts also write the plotted values as source
data (`..._SourceData_v##.xlsx` in `01_Data/02_Processed`).

## License

The code is released under the MIT License (see `LICENSE`). The data belong to their original providers and are subject
to their terms of use.

## Citation

If you use this code, please cite the article above (citation details will be added on publication).
