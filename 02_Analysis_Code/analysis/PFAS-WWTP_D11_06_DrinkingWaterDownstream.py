"""PFAS-WWTP_D11_06_DrinkingWaterDownstream.py -- surface-water drinking water systems along rivers downstream of WWTPs predicted to
have high ΣPFAS loads.

Systems: active community water systems (SDWIS, PWS_TYPE_CODE = CWS, PWS_ACTIVITY_CODE = A) whose primary source is
surface water: SW (own surface-water source) or SWP (purchased surface water).
Service areas: EPA Community Water System Service Area Boundaries v3.0, as the 2020 Census blocks they cover
(Census_Tables/Blocks_V_3_0.csv); each block is located at its internal point (PFAS-WWTP_D10_05a_GetCensusBlocks.py, blocks
with population only).
A system is counted for a downstream distance D and buffer width W when at least one block of its service area lies within
W km of a river point that is at most D river km downstream of a high-load WWTP (same river points as step 05).
This is a proximity screen: the location of the intakes is not public, so a service area next to an affected river does not
prove that the system draws water from it.

Two probability tiers: P(high ΣPFAS load) >= 0.5 and >= 0.75.
Input : 01_Data/02_Processed/PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx (from step 04); 01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS/.../HydroRIVERS_v10_na.shp and .dbf
        01_Data/02_Processed/PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv
        01_Data/01_Raw/PFAS-WWTP_D11_DrinkingWater/3_0/Census_Tables/Blocks_V_3_0.csv
        01_Data/01_Raw/PFAS-WWTP_D11_DrinkingWater/SDWA_PUB_WATER_SYSTEMS.csv (EPA ECHO SDWA download)
Output: 01_Data/02_Processed/PFAS-WWTP_D11_Processed_DrinkingWaterDownstream_v03.xlsx
        README; Systems_<tier> (number of SW + SWP systems), Pop_served_<tier> (people served by them),
        Systems_SW_<tier> and Pop_served_SW_<tier> (own surface-water source only); rows = D, columns = W
        Systems_D20 (the systems counted at D = 20 km for W = 0.5, 1, 2, 5 km, P >= 0.5)
"""
import glob
import os
import struct

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- settings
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
REACH_XLSX = os.path.join(PROC, "PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx")
SHP = glob.glob(os.path.join(RAW, "PFAS-WWTP_D09_HydroRIVERS", "**", "HydroRIVERS_v10_na.shp"), recursive=True)[0]
DW_DIR = os.path.join(RAW, "PFAS-WWTP_D11_DrinkingWater")
BLOCK_CSV = os.path.join(PROC, "PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv")
XWALK_CSV = os.path.join(DW_DIR, "3_0", "Census_Tables", "Blocks_V_3_0.csv")
SDWA_CSV = os.path.join(DW_DIR, "SDWA_PUB_WATER_SYSTEMS.csv")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D11_Processed_DrinkingWaterDownstream_v03.xlsx")
WIDTHS = np.round(np.arange(0.25, 5.001, 0.25), 2)
DISTS = np.arange(0, 51, 1)
LIST_D, LIST_W = 20, [0.5, 1, 2, 5]
STEP_KM = 0.25
TIERS = {"P050": "Dist_start_km", "P075": "Dist_start_km_P075"}


def km_xy(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area projection in kilometres (same as step 04 and the maps)."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    return 6371.0 * np.column_stack([rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))])


# ---------------------------------------------------------------- 1. affected river points (as in step 05)
reach = pd.read_excel(REACH_XLSX, sheet_name="Reaches_Load_PFAS10").set_index("HYRIV_ID")
with open(SHP[:-4] + ".dbf", "rb") as f:
    head = f.read(32)
    n_rec, head_len, rec_len = struct.unpack("<IHH", head[4:12])
    width = f.read(32)[16]
    f.seek(head_len)
    raw = np.frombuffer(f.read(n_rec * rec_len), dtype=f"S{rec_len}")
rec_id = np.array([int(r[1:1 + width]) for r in raw])
def reach_point_dist(frac, length_km, d_top, snaps):
    """River distance (km) from the nearest outfall upstream, for points at fractions `frac` (0 = upstream end) of a reach.
    d_top: distance at the upstream end of the reach from plants further upstream (NaN if none); snaps: fractions of the
    reach at which the outfalls of plants on this reach are located. A point is (frac - a) * length below the nearest
    outfall a <= frac on the reach, or d_top + frac * length below the upstream end; points above the outfall that are not
    downstream of any other plant are not affected (NaN)."""
    d = d_top + frac * length_km if np.isfinite(d_top) else np.full(frac.shape, np.nan)
    for a in snaps:                                       # ascending: nearer outfalls override
        m = frac >= a - 1e-9
        d[m] = (frac[m] - a) * length_km
    return d


def reach_snaps(v):
    """Outfall fractions stored as 'a1;a2' in the step-04 table -> sorted list of floats."""
    return sorted(float(x) for x in str(v).split(";")) if pd.notna(v) and str(v) != "" else []

pts_xy, pts_d = [], {t: [] for t in TIERS}
with open(SHP, "rb") as f:
    buf = f.read()
offset, rec = 100, 0
while offset < len(buf):
    content_len = struct.unpack_from(">i", buf, offset + 4)[0] * 2
    rid = rec_id[rec]
    if rid in reach.index:
        c = offset + 8
        n_parts, n_pts = struct.unpack_from("<2i", buf, c + 36)
        ll = np.frombuffer(buf, dtype="<f8", count=n_pts * 2, offset=c + 44 + 4 * n_parts).reshape(-1, 2)
        xy = km_xy(ll[:, 0], ll[:, 1])
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        r = reach.loc[rid]
        snaps = {"": reach_snaps(r.Snap_fracs), "_P075": reach_snaps(r.Snap_fracs_P075)}
        s = np.arange(0, cum[-1] + 1e-9, STEP_KM) if cum[-1] > 0 else np.array([0.0])
        s = np.unique(np.concatenate([s, cum[-1] * np.array(snaps[""] + snaps["_P075"])]))      # include the outfall points
        pts_xy.append(np.column_stack([np.interp(s, cum, xy[:, 0]), np.interp(s, cum, xy[:, 1])]))
        frac = s / cum[-1] if cum[-1] > 0 else np.zeros(1)
        for t in TIERS:
            suf = "" if t == "P050" else "_P075"
            d = reach_point_dist(frac, r.LENGTH_KM, r[f"Dist_top_km{suf}"], snaps[suf])
            pts_d[t].append(np.where(np.isnan(d), np.inf, d))
    offset += 8 + content_len
    rec += 1
pts_xy = np.vstack(pts_xy)
pts_d = {t: np.concatenate(v) for t, v in pts_d.items()}

# ---------------------------------------------------------------- 2. surface-water community water systems and their blocks
sdwa = pd.read_csv(SDWA_CSV, dtype=str, usecols=["PWSID", "PWS_NAME", "STATE_CODE", "PWS_TYPE_CODE", "PWS_ACTIVITY_CODE",
                                                 "PRIMARY_SOURCE_CODE", "POPULATION_SERVED_COUNT"])
sw = sdwa[(sdwa.PWS_TYPE_CODE == "CWS") & (sdwa.PWS_ACTIVITY_CODE == "A") & sdwa.PRIMARY_SOURCE_CODE.isin(["SW", "SWP"])]
sw = sw.drop_duplicates("PWSID").set_index("PWSID")
sw["POPULATION_SERVED_COUNT"] = pd.to_numeric(sw.POPULATION_SERVED_COUNT, errors="coerce").fillna(0)
xw = pd.read_csv(XWALK_CSV, usecols=["GEOID20", "PWSID"], dtype=str)
xw = xw[xw.PWSID.isin(sw.index)]
blk = pd.read_csv(BLOCK_CSV, usecols=["GEOID", "LAT", "LON"], dtype={"GEOID": str}).set_index("GEOID")
xw = xw[xw.GEOID20.isin(blk.index)]
systems = np.array(sorted(xw.PWSID.unique()))
sys_idx = np.searchsorted(systems, xw.PWSID.values)
blocks = xw.GEOID20.unique()
blk_idx = pd.Index(blocks).get_indexer(xw.GEOID20.values)
bxy = km_xy(blk.loc[blocks, "LON"].values, blk.loc[blocks, "LAT"].values)
pop_served = sw.loc[systems, "POPULATION_SERVED_COUNT"].values
is_sw = (sw.loc[systems, "PRIMARY_SOURCE_CODE"] == "SW").values
print(f"surface-water CWS: {len(sw):,} active (SW {int((sw.PRIMARY_SOURCE_CODE == 'SW').sum()):,}, "
      f"SWP {int((sw.PRIMARY_SOURCE_CODE == 'SWP').sum()):,}); with a service area: {len(systems):,}; blocks: {len(blocks):,}")

# ---------------------------------------------------------------- 3. per D: shortest distance from each system to the river
sheets, listing = {}, None
for t in TIERS:
    n_sys, n_pop, n_sys_sw, n_pop_sw = (np.zeros((len(DISTS), len(WIDTHS))) for _ in range(4))
    for i, d in enumerate(DISTS):
        sel = pts_d[t] <= d
        if not sel.any():
            continue
        dist = cKDTree(pts_xy[sel]).query(bxy, distance_upper_bound=WIDTHS.max())[0]
        sys_min = np.full(len(systems), np.inf)
        np.minimum.at(sys_min, sys_idx, dist[blk_idx])
        for j, w in enumerate(WIDTHS):
            hit = sys_min <= w
            n_sys[i, j], n_pop[i, j] = hit.sum(), pop_served[hit].sum()
            n_sys_sw[i, j], n_pop_sw[i, j] = (hit & is_sw).sum(), pop_served[hit & is_sw].sum()
        if t == "P050" and d == LIST_D:
            listing = sw.loc[systems, ["PWS_NAME", "STATE_CODE", "PRIMARY_SOURCE_CODE", "POPULATION_SERVED_COUNT"]].copy()
            listing["Distance_to_affected_river_km"] = np.round(sys_min, 2)
            for w in LIST_W:
                listing[f"Counted_W{w:g}"] = sys_min <= w
            listing = listing[listing[f"Counted_W{LIST_W[-1]:g}"]].sort_values("Distance_to_affected_river_km")
    idx = pd.Index(DISTS, name="Downstream distance D (km)")
    cols = [f"W = {w:g} km" for w in WIDTHS]
    sheets[f"Systems_{t}"] = pd.DataFrame(n_sys.astype(int), idx, cols)
    sheets[f"Pop_served_{t}"] = pd.DataFrame(n_pop.astype(int), idx, cols)
    sheets[f"Systems_SW_{t}"] = pd.DataFrame(n_sys_sw.astype(int), idx, cols)
    sheets[f"Pop_served_SW_{t}"] = pd.DataFrame(n_pop_sw.astype(int), idx, cols)
    print(t, "| D 20 km, W 1 km:", int(n_sys[DISTS == 20, WIDTHS == 1][0]), "systems,",
          int(n_pop[DISTS == 20, WIDTHS == 1][0]), "people served")

# ---------------------------------------------------------------- 4. write
readme = pd.DataFrame({"Item": ["Script", "Systems", "Service areas", "Rule", "Caveat", "Tiers", "Sheets"],
                       "Description": [
                           "PFAS-WWTP_D11_06_DrinkingWaterDownstream.py",
                           f"Active community water systems with surface water as primary source (SW: own source; SWP: "
                           f"purchased), SDWIS via EPA ECHO: {len(sw):,} systems, {len(systems):,} with a service area.",
                           "EPA CWS Service Area Boundaries v3.0, as 2020 Census blocks (Blocks_V_3_0.csv); block "
                           "location = internal point.",
                           "A system is counted at (D, W) if any block of its service area lies within W km of a river point "
                           "at most D river km downstream of a high-load WWTP.",
                           "Proximity screen: intake locations are not public, so being next to an affected river does not "
                           "prove that the system draws water from it.",
                           "P050: P(high ΣPFAS load) >= 0.5; P075: >= 0.75.",
                           "Systems_*: number of SW + SWP systems; Pop_served_*: population served by them (SDWIS); *_SW_*: "
                           "own surface-water source only. Rows D = 0-50 km, columns W = 0.25-5 km. Systems_D20: the "
                           "systems counted at D = 20 km (P >= 0.5)."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    for name, df in sheets.items():
        df.to_excel(w, sheet_name=name)
    listing.to_excel(w, sheet_name=f"Systems_D{LIST_D}")
print("written", OUT_XLSX)
