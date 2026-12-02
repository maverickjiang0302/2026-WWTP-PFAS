"""PFAS-WWTP_D12_07_CroplandDownstream.py -- cropland along rivers downstream of WWTPs predicted to have high ΣPFAS loads.

Cropland: USDA NASS Cropland Data Layer 2025 (30 m), aggregated to 300 m cells by PFAS-WWTP_D12_07a_AggregateCDL.py. Cropland =
all CDL crop classes (1-61, 66-77, 204-254: field crops, vegetables, fruit, nuts, hay, fallow/idle cropland); class 176
(grassland/pasture) is left out because it is not tilled cropland. Each 300 m cell carries its cropland area (number of
cropland pixels x 900 m2) at the cell centre.
A cell is counted for a downstream distance D and buffer width W when its centre lies within W km of a river point that is
at most D river km downstream of a high-load WWTP (same river points as step 05 and step 06).

Two probability tiers: P(high ΣPFAS load) >= 0.5 and >= 0.75.
Input : 01_Data/02_Processed/PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx (from step 04); 01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS/.../HydroRIVERS_v10_na.shp and .dbf
        01_Data/02_Processed/PFAS-WWTP_D12_Processed_CDL2025_300m_AgClasses_v01.npz (from PFAS-WWTP_D12_07a_AggregateCDL.py)
Output: 01_Data/02_Processed/PFAS-WWTP_D12_Processed_CroplandDownstream_v03.xlsx
        README; Cropland_<tier> (cropland area, km2) and Share_<tier> (% of contiguous-U.S. cropland);
        rows = downstream distance D (0-50 km), columns = buffer width W (0.25-5 km)
Only numpy, scipy and pandas are needed (EPSG:5070 is converted to longitude/latitude with the formulas below).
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
CDL_NPZ = os.path.join(PROC, "PFAS-WWTP_D12_Processed_CDL2025_300m_AgClasses_v01.npz")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D12_Processed_CroplandDownstream_v03.xlsx")
WIDTHS = np.round(np.arange(0.25, 5.001, 0.25), 2)
DISTS = np.arange(0, 51, 1)
STEP_KM = 0.25
TIERS = {"P050": "Dist_start_km", "P075": "Dist_start_km_P075"}
NOT_CROP = [176]                                    # grassland/pasture


def km_xy(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area projection in kilometres (same as step 04 and the maps)."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    return 6371.0 * np.column_stack([rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))])


def albers_inverse(x, y, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5, a=6378137.0, f=1 / 298.257222101):
    """Ellipsoidal Albers equal-area (EPSG:5070, NAD83/GRS80, metres) -> longitude, latitude (Snyder 1987, eq. 14)."""
    e2 = f * (2 - f)
    e = np.sqrt(e2)

    def q(phi):
        s = np.sin(phi)
        return (1 - e2) * (s / (1 - e2 * s * s) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))

    def m(phi):
        return np.cos(phi) / np.sqrt(1 - e2 * np.sin(phi) ** 2)

    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (m(p1) ** 2 - m(p2) ** 2) / (q(p2) - q(p1))
    C = m(p1) ** 2 + n * q(p1)
    rho0 = a * np.sqrt(C - n * q(lat0)) / n
    rho = np.hypot(x, rho0 - y)
    qq = (C - (rho * n / a) ** 2) / n
    phi = np.arcsin(np.clip(qq / 2, -1, 1))
    for _ in range(8):
        s = np.sin(phi)
        phi = phi + (1 - e2 * s * s) ** 2 / (2 * np.cos(phi)) * (
            qq / (1 - e2) - s / (1 - e2 * s * s) + np.log((1 - e * s) / (1 + e * s)) / (2 * e))
    return np.degrees(lon0 + np.arctan2(x, rho0 - y) / n), np.degrees(phi)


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
print("affected river points:", len(pts_xy))

# ---------------------------------------------------------------- 2. cropland per 300 m cell
cdl = np.load(CDL_NPZ)
keep = ~np.isin(cdl["cls"], NOT_CROP)
cell_id = cdl["row"][keep].astype(np.int64) * 20000 + cdl["col"][keep]
cells, inv = np.unique(cell_id, return_inverse=True)
area = np.bincount(inv, weights=cdl["n"][keep].astype(float)) * 900 / 1e6      # km2 per cell
del cell_id, inv, keep
us_crop = area.sum()
x0, y0, size = float(cdl["x0"]), float(cdl["y0"]), float(cdl["cell"])
lon, lat = albers_inverse(x0 + (cells % 20000 + 0.5) * size, y0 - (cells // 20000 + 0.5) * size)
err = np.abs(np.column_stack(albers_inverse(cdl["check_x"], cdl["check_y"]))
             - np.column_stack([cdl["check_lon"], cdl["check_lat"]])).max()
print(f"cropland cells: {len(cells):,}, {us_crop:,.0f} km2; coordinate check, max error {err:.1e} degrees")
cxy = km_xy(lon, lat)
near = np.isfinite(cKDTree(pts_xy).query(cxy, distance_upper_bound=WIDTHS.max())[0])
cxy, area = cxy[near], area[near]
print(f"cells within {WIDTHS.max():g} km of an affected river: {near.sum():,}")

# ---------------------------------------------------------------- 3. grid of D x W
grids = {}
for t in TIERS:
    grid = np.zeros((len(DISTS), len(WIDTHS)))
    for i, d in enumerate(DISTS):
        sel = pts_d[t] <= d
        if not sel.any():
            continue
        dist = cKDTree(pts_xy[sel]).query(cxy, distance_upper_bound=WIDTHS.max())[0]
        grid[i] = [area[dist <= w].sum() for w in WIDTHS]
    grids[t] = pd.DataFrame(grid.round(1), index=pd.Index(DISTS, name="Downstream distance D (km)"),
                            columns=[f"W = {w:g} km" for w in WIDTHS])
    print(t, "| D 20 km, W 1 km:", grids[t].loc[20, "W = 1 km"], "km2 | D 20 km, W 5 km:", grids[t].loc[20, "W = 5 km"], "km2")

# ---------------------------------------------------------------- 4. write
readme = pd.DataFrame({"Item": ["Script", "Cropland", "Rule", "Tiers", "Sheets"],
                       "Description": [
                           "PFAS-WWTP_D12_07_CroplandDownstream.py",
                           f"USDA NASS Cropland Data Layer 2025, crop classes 1-61, 66-77 and 204-254 (grassland/pasture, "
                           f"class 176, excluded), aggregated to 300 m cells: {us_crop:,.0f} km2 in the contiguous U.S.",
                           "A 300 m cell is counted at (D, W) if its centre lies within W km of a river point at most D river km "
                           "downstream of a high-load WWTP.",
                           "P050: P(high ΣPFAS load) >= 0.5; P075: >= 0.75.",
                           "Cropland_*: cropland area (km2); Share_*: % of contiguous-U.S. cropland. Rows D = 0-50 km, "
                           "columns W = 0.25-5 km."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    for t in TIERS:
        grids[t].to_excel(w, sheet_name=f"Cropland_{t}")
        (100 * grids[t] / us_crop).round(3).to_excel(w, sheet_name=f"Share_{t}")
print("written", OUT_XLSX)
