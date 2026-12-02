# Processed data

This folder holds three provided input tables and receives every file written by the scripts.

Provided inputs (tracked in the repository):

- `PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx`: 441 training WWTPs (US EPA PFAS Analytic Tools and the California
  WWTP-PFAS-CA database, pooled) with effluent ΣPFAS (sum of PFBA, PFPeA, PFHxA, PFHpA, PFOA, PFBS, PFHxS, PFOS, PFNA and
  PFDA) and PFOA concentrations and loads, the 36 predictors, a variable dictionary and the ΣPFAS definition.
- `PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx`: the 36 predictors for the 15,555 WWTPs of the 2022
  Clean Watersheds Needs Survey in the contiguous United States, with a variable dictionary. The scripts remove plants with a missing or implausibly low design flow (96 plants; see the
  main README).
- `PFAS-WWTP_D01_Processed_EPA_POTW_PFAS_Clean_v02.xlsx`: effluent PFAS concentrations reported to the US EPA by publicly
  owned treatment works (wide format, mg/L as reported).

Files written by the scripts are named `PFAS-WWTP_<datasets>_Processed_<content>_v##.xlsx` (or `.csv`, `.npz`); each script
header lists the files it reads and writes.
