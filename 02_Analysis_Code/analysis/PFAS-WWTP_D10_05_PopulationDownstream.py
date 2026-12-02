"""PFAS-WWTP_D10_05_PopulationDownstream.py -- people living along rivers downstream of WWTPs predicted to have high ΣPFAS loads.

Continuous matching of 2020 Census blocks (5.75 million populated blocks, contiguous U.S. + DC) to the affected river
reaches of PFAS-WWTP_D09_04_DownstreamReaches.py. A block is counted for a downstream distance D and a buffer width W when its
internal point lies within W km of a river point that is at most D river km downstream of a high-load WWTP.
For every D (0-50 km, every 1 km) the distance from each block to the nearest such river point is computed, so the
population is obtained for every combination of D and W (0.25-5 km, every 0.25 km).

Two probability tiers: P(high ΣPFAS load) >= 0.5 and >= 0.75.
River points: HydroRIVERS vertices of the affected reaches, densified to <= 0.25 km spacing; the downstream distance of
a point is interpolated linearly between the start and the end of its reach.
For later analyses by income, race, age and poverty (ACS, block groups), the affected population of each block group
(sum of its affected blocks) is saved for selected combinations of D and W.

Input : 01_Data/02_Processed/PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx (sheet Reaches_Load_PFAS10, from PFAS-WWTP_D09_04_DownstreamReaches.py)
        01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS/.../HydroRIVERS_v10_na.shp and .dbf
        01_Data/02_Processed/PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv (from PFAS-WWTP_D10_05a_GetCensusBlocks.py)
Output: 01_Data/02_Processed/PFAS-WWTP_D10_Processed_PopulationDownstream_v03.xlsx
        README; Population_P050 and Population_P075 (people; rows = downstream distance D, columns = buffer width W);
        Share_P050 and Share_P075 (% of the contiguous U.S. population)
        01_Data/02_Processed/PFAS-WWTP_D10_Processed_PopulationDownstreamBlockGroups_v03.csv
        one row per block group with any affected population: GEOID (12 digits), total population and the affected
        population Pop_<tier>_D<d>_W<w> for D = 10, 20, 30, 40, 50 km and W = 0.5, 1, 2, 5 km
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
BLOCK_CSV = os.path.join(PROC, "PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D10_Processed_PopulationDownstream_v03.xlsx")
OUT_BG = os.path.join(PROC, "PFAS-WWTP_D10_Processed_PopulationDownstreamBlockGroups_v03.csv")
WIDTHS = np.round(np.arange(0.25, 5.001, 0.25), 2)    # buffer width on each side of the river (km)
DISTS = np.arange(0, 51, 1)                         # downstream distance (km)
BG_DISTS = [10, 20, 30, 40, 50]                    # combinations saved per block group
BG_WIDTHS = [0.5, 1, 2, 5]
STEP_KM = 0.25                                       # densify river lines to this spacing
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


# ---------------------------------------------------------------- 1. affected river points with downstream distance
reach = pd.read_excel(REACH_XLSX, sheet_name="Reaches_Load_PFAS10").set_index("HYRIV_ID")
with open(SHP[:-4] + ".dbf", "rb") as f:            # HYRIV_ID of every record (first field of the .dbf)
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
print("affected river points:", len(pts_xy))

# ---------------------------------------------------------------- 2. census blocks within 10 km of any affected point
blk = pd.read_csv(BLOCK_CSV, dtype={"GEOID": str, "STATEFP": str})
us_pop = int(blk.POP20.sum())
bxy = km_xy(blk.LON.values, blk.LAT.values)
near = np.isfinite(cKDTree(pts_xy).query(bxy, distance_upper_bound=WIDTHS.max())[0])
blk, bxy = blk[near].reset_index(drop=True), bxy[near]
pop = blk.POP20.values
bg_id = blk.GEOID.str[:12].values
print(f"census blocks: {len(near):,} ({us_pop:,} people); within {WIDTHS.max():g} km of an affected river: {len(blk):,}")

# ---------------------------------------------------------------- 3. distance to the nearest river point within D, for every D
grids, bg_cols = {}, {}
for t in TIERS:
    grid = np.zeros((len(DISTS), len(WIDTHS)))
    for i, d in enumerate(DISTS):
        sel = pts_d[t] <= d
        if not sel.any():
            continue
        dist = cKDTree(pts_xy[sel]).query(bxy, distance_upper_bound=WIDTHS.max())[0]
        grid[i] = [pop[dist <= w].sum() for w in WIDTHS]
        if d in BG_DISTS:
            for w in BG_WIDTHS:
                bg_cols[f"Pop_{t}_D{d}_W{w:g}"] = pd.Series(np.where(dist <= w, pop, 0)).groupby(bg_id).sum()
    grids[t] = pd.DataFrame(grid.astype(int), index=pd.Index(DISTS, name="Downstream distance D (km)"),
                            columns=[f"W = {w:g} km" for w in WIDTHS])
    print(t, "| D 20 km, W 1 km:", int(grids[t].loc[20, "W = 1 km"]), "| D 20 km, W 5 km:", int(grids[t].loc[20, "W = 5 km"]))

# ---------------------------------------------------------------- 4. write
bg_tot = pd.read_csv(BLOCK_CSV, dtype={"GEOID": str}, usecols=["GEOID", "POP20"])
bg_tot = bg_tot.groupby(bg_tot.GEOID.str[:12]).POP20.sum().rename("Population_total")
bg_out = pd.concat([bg_tot, pd.DataFrame(bg_cols)], axis=1).fillna(0).astype(int)
bg_out = bg_out[bg_out.drop(columns="Population_total").sum(axis=1) > 0]
bg_out.index.name = "GEOID"
bg_out.to_csv(OUT_BG)

readme = pd.DataFrame({"Item": ["Script", "Purpose", "Census blocks", "River points", "Rule", "Tiers", "Grid sheets",
                                "Block group table"],
                       "Description": [
                           "PFAS-WWTP_D10_05_PopulationDownstream.py",
                           "Population living along rivers downstream of WWTPs predicted to have high ΣPFAS loads.",
                           f"2020 Census blocks with population, contiguous U.S. + DC: {us_pop:,} people; location = block "
                           "internal point.",
                           f"Affected HydroRIVERS reaches from step 04, densified to {STEP_KM} km; downstream distance "
                           "interpolated along each reach.",
                           "A block is counted at (D, W) if its internal point lies within W km of a river point that is at "
                           "most D river km downstream of a high-load WWTP (D = 0: the plant outfall only).",
                           "P050: P(high ΣPFAS load) >= 0.5; P075: >= 0.75.",
                           "Population_*: people; Share_*: % of the contiguous U.S. population. Rows D = 0-50 km "
                           "(1 km steps), columns W = 0.25-5 km (0.25 km steps).",
                           "Population_downstream_blockgroups.csv: affected population of each block group (sum of its "
                           "affected blocks) for D = 10, 20, 30, 40, 50 km and W = 0.5, 1, 2, 5 km; join ACS "
                           "tables by the 12-digit GEOID."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    for t in TIERS:
        grids[t].to_excel(w, sheet_name=f"Population_{t}")
        (100 * grids[t] / us_pop).round(2).to_excel(w, sheet_name=f"Share_{t}")
print("written", OUT_XLSX, "and", OUT_BG, f"({len(bg_out):,} block groups)")
