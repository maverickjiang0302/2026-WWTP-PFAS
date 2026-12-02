"""PFAS-WWTP_D15_06b_PrivateWellsDownstream.py -- private domestic wells along rivers downstream of WWTPs predicted to have
high ΣPFAS loads.

Wells   : EPA ORD estimates of domestic water sources in 2020 (Murray et al. 2025, Water Research 276:123171): for every
          2020 census block, the housing units on private wells (Est_Wells_2020) and the people on private wells
          (Pop_Wells). One household on a private well = one private well.
Location: each block at its internal point (2020 Census, PFAS-WWTP_D10_05a_GetCensusBlocks.py; populated blocks only).
Rule    : a block's wells are counted for a downstream distance D and buffer width W when its internal point lies within
          W km of a river point that is at most D river km downstream of a high-load WWTP (same river points as steps
          05-07). D = 0-50 km (1 km steps), W = 0.25-5 km (0.25 km steps).
          As for the drinking water systems (step 06) this is a proximity screen: wells draw groundwater, and being near
          an affected river does not show that a well is affected.
Tiers   : P(high ΣPFAS load) >= 0.5 and >= 0.75.
Baseline: D = 20 km, W = 1 km, by Census region (Northeast, Midwest, South, West), for Fig. 3 and Supplementary Fig. 15.

Input : 01_Data/02_Processed/PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx (step 04)
        01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS/.../HydroRIVERS_v10_na.shp and .dbf
        01_Data/02_Processed/PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv (step 05a)
        01_Data/01_Raw/PFAS-WWTP_D15_PrivateWells/ : Well_Estimates_2020_Blocks.csv, or the gzip parts
        PFAS-WWTP_D15_2026-10-23_EPA_PrivateWells2020_Blocks.csv.gz.part00-02 (read directly, no need to extract)
Output: 01_Data/02_Processed/PFAS-WWTP_D15_Processed_PrivateWellsDownstream_v03.xlsx
        README; Wells_P050 / Wells_P075 (households on private wells); Pop_wells_P050 / Pop_wells_P075 (people on
        private wells); Share_P050 / Share_P075 (% of contiguous-U.S. private-well households); rows = D, columns = W;
        Baseline_regions (D = 20 km, W = 1 km)
Run   : python PFAS-WWTP_D15_06b_PrivateWellsDownstream.py      (about 5 minutes)
"""
import glob
import gzip
import io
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
REACH_XLSX = os.path.join(PROC, "PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx")
SHP = glob.glob(os.path.join(RAW, "PFAS-WWTP_D09_HydroRIVERS", "**", "HydroRIVERS_v10_na.shp"), recursive=True)[0]
BLOCK_CSV = os.path.join(PROC, "PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv")
WELL_DIR = os.path.join(RAW, "PFAS-WWTP_D15_PrivateWells")
WELL_CSV = os.path.join(WELL_DIR, "Well_Estimates_2020_Blocks.csv")
WELL_PARTS = sorted(glob.glob(os.path.join(WELL_DIR, "*_Blocks.csv.gz.part*")))
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D15_Processed_PrivateWellsDownstream_v03.xlsx")
WIDTHS = np.round(np.arange(0.25, 5.001, 0.25), 2)
DISTS = np.arange(0, 51, 1)
BASE_D, BASE_W = 20, 1
STEP_KM = 0.25
TIERS = {"P050": "Dist_start_km", "P075": "Dist_start_km_P075"}
EXCLUDE = {"AK", "HI", "PR"}                               # contiguous U.S. + DC, as the rest of the analysis
REGIONS = {  # U.S. Census Bureau regions
    "Northeast": ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"],
    "Midwest": ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"],
    "South": ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV", "AL", "KY", "MS", "TN", "AR", "LA", "OK", "TX"],
    "West": ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "CA", "OR", "WA"]}
STATE_REGION = {s: r for r, ss in REGIONS.items() for s in ss}


def km_xy(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area projection in kilometres (same as steps 04-07)."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    return 6371.0 * np.column_stack([rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))])


class JoinedParts(io.RawIOBase):
    """Read several files one after another as one stream (the gzip parts of the raw CSV)."""

    def __init__(self, paths):
        self.files = [open(p, "rb") for p in paths]

    def readable(self):
        return True

    def readinto(self, b):
        while self.files:
            n = self.files[0].readinto(b)
            if n:
                return n
            self.files.pop(0).close()
        return 0


# ---------------------------------------------------------------- 1. affected river points (as in steps 05-07)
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

# ---------------------------------------------------------------- 2. private wells per block, located at the block internal point
cols = ["State", "GEOID_Block", "Housing_Units", "Est_Wells_2020", "Pop_Wells"]
if os.path.exists(WELL_CSV):
    wells = pd.read_csv(WELL_CSV, usecols=cols, dtype={"State": str, "GEOID_Block": str})
else:
    wells = pd.read_csv(gzip.GzipFile(fileobj=io.BufferedReader(JoinedParts(WELL_PARTS))), usecols=cols,
                        dtype={"State": str, "GEOID_Block": str})
wells = wells[~wells.State.isin(EXCLUDE)]
us_wells, us_pop = wells.Est_Wells_2020.sum(), wells.Pop_Wells.sum()
us_region = wells.assign(Region=wells.State.map(STATE_REGION)).groupby("Region")[["Est_Wells_2020", "Pop_Wells"]].sum()
wells = wells[wells.Est_Wells_2020 > 0]
blk = pd.read_csv(BLOCK_CSV, usecols=["GEOID", "LAT", "LON"], dtype={"GEOID": str}).set_index("GEOID")
located = wells.GEOID_Block.isin(blk.index)
print(f"contiguous U.S.: {us_wells:,.0f} households and {us_pop:,.0f} people on private wells; blocks with wells: "
      f"{len(wells):,}, located: {located.sum():,} ({wells.Est_Wells_2020[located].sum() / us_wells:.1%} of wells)")
wells = wells[located]
wxy = km_xy(blk.loc[wells.GEOID_Block, "LON"].values, blk.loc[wells.GEOID_Block, "LAT"].values)
n_w, n_p = wells.Est_Wells_2020.values.astype(float), wells.Pop_Wells.values.astype(float)
region = wells.State.map(STATE_REGION).values

# ---------------------------------------------------------------- 3. per D: distance from each block to the affected river
sheets, base_rows = {}, {}
for t in TIERS:
    w_grid, p_grid = np.zeros((len(DISTS), len(WIDTHS))), np.zeros((len(DISTS), len(WIDTHS)))
    for i, d in enumerate(DISTS):
        sel = pts_d[t] <= d
        if not sel.any():
            continue
        dist = cKDTree(pts_xy[sel]).query(wxy, distance_upper_bound=WIDTHS.max())[0]
        order = np.argsort(dist)
        cw, cp, ds = np.cumsum(n_w[order]), np.cumsum(n_p[order]), dist[order]
        k = np.searchsorted(ds, WIDTHS, side="right")
        w_grid[i] = np.where(k > 0, cw[np.maximum(k - 1, 0)], 0)
        p_grid[i] = np.where(k > 0, cp[np.maximum(k - 1, 0)], 0)
        if d == BASE_D:
            hit = dist <= BASE_W
            base_rows[t] = pd.DataFrame({"w": n_w[hit], "p": n_p[hit], "Region": region[hit]}).groupby("Region").sum()
    idx = pd.Index(DISTS, name="Downstream distance D (km)")
    cnames = [f"W = {w:g} km" for w in WIDTHS]
    sheets[f"Wells_{t}"] = pd.DataFrame(np.round(w_grid).astype(int), idx, cnames)
    sheets[f"Pop_wells_{t}"] = pd.DataFrame(np.round(p_grid).astype(int), idx, cnames)
    sheets[f"Share_{t}"] = pd.DataFrame(np.round(100 * w_grid / us_wells, 3), idx, cnames)
    print(t, f"| D {BASE_D} km, W {BASE_W} km: {w_grid[DISTS == BASE_D, WIDTHS == BASE_W][0]:,.0f} private wells, "
             f"{p_grid[DISTS == BASE_D, WIDTHS == BASE_W][0]:,.0f} people")

# ---------------------------------------------------------------- 4. baseline by Census region
rows = []
for r in list(REGIONS) + ["All regions"]:
    get = (lambda df, c: df[c].sum()) if r == "All regions" else (lambda df, c: df[c].get(r, 0))
    tot_w = us_wells if r == "All regions" else us_region.loc[r, "Est_Wells_2020"]
    tot_p = us_pop if r == "All regions" else us_region.loc[r, "Pop_Wells"]
    w50, w75 = get(base_rows["P050"], "w"), get(base_rows["P075"], "w")
    p50, p75 = get(base_rows["P050"], "p"), get(base_rows["P075"], "p")
    rows.append({"Group": r, "Unit": "private wells (households)", "P050": round(w50), "P075": round(w75),
                 "US_total": round(tot_w), "Share_P050_pct": round(100 * w50 / tot_w, 2),
                 "Share_P075_pct": round(100 * w75 / tot_w, 2), "People_P050": round(p50), "People_P075": round(p75),
                 "People_US_total": round(tot_p)})
baseline = pd.DataFrame(rows)
print(baseline.to_string(index=False))

# ---------------------------------------------------------------- 5. write
readme = pd.DataFrame({"Item": ["Script", "Wells", "Location", "Rule", "Caveat", "Tiers", "Sheets"],
                       "Description": [
                           "PFAS-WWTP_D15_06b_PrivateWellsDownstream.py",
                           "EPA ORD 2020 block-level estimates of domestic water sources (Murray et al. 2025, Water Research "
                           "276:123171); housing units on private wells (Est_Wells_2020) = private wells; people on private "
                           f"wells (Pop_Wells). Contiguous U.S. + DC: {us_wells:,.0f} wells, {us_pop:,.0f} people.",
                           "Each block at its 2020 Census internal point (populated blocks only).",
                           "A block's wells are counted at (D, W) if its internal point lies within W km of a river point at "
                           "most D river km downstream of a high-load WWTP (same river points as steps 05-07).",
                           "Proximity screen: wells draw groundwater; being near an affected river does not show that a well "
                           "is affected.",
                           "P050: P(high ΣPFAS load) >= 0.5; P075: >= 0.75.",
                           "Wells_*: households on private wells; Pop_wells_*: people on private wells; Share_*: % of "
                           "contiguous-U.S. private wells; rows D = 0-50 km, columns W = 0.25-5 km. Baseline_regions: "
                           f"D = {BASE_D} km, W = {BASE_W} km, by Census region."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    for name, df in sheets.items():
        df.to_excel(w, sheet_name=name)
    baseline.to_excel(w, sheet_name="Baseline_regions", index=False)
print("written", OUT_XLSX)
