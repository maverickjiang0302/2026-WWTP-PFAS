"""PFAS-WWTP_D09-D12_09_BaselineD20W1.py -- who and what lies along rivers downstream of WWTPs predicted to have high ΣPFAS loads, in the
baseline scenario: up to D = 20 river km downstream and within W = 1 km of the river.

For both probability tiers (P(high ΣPFAS load) >= 0.5 and >= 0.75):
  Population groups   2020 Census block population within the buffer (as in step 05), summed by block group and split
                      into groups with the block-group composition of the ACS 2019-2023 5-year estimates:
                      age (B01001: children < 18, adults 18-64, older adults >= 65), race and Hispanic origin
                      (B03002), and income (block groups by median household income, B19013, relative to the U.S.
                      median: low-income < 2/3, middle-income 2/3-2, high-income > 2 times the median; Pew Research
                      Center thresholds).
  Drinking water      active surface-water community water systems with service area within the buffer (as in step 06),
                      by EPA size class of population served (very small <= 500, small 501-3,300, medium 3,301-10,000,
                      large 10,001-100,000, very large > 100,000).
  Cropland            CDL 2025 cropland within the buffer (as in step 07), by crop group.
Each table also gives the contiguous-U.S. total of the group and the share (%) within the buffer.
Input : 01_Data/02_Processed/PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx (step 04); 01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS/.../HydroRIVERS_v10_na.shp and .dbf
        01_Data/02_Processed/PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv (step 05a)
        01_Data/01_Raw/PFAS-WWTP_D10_Census/acsdt5y2023-b01001.dat.txt, -b03002.dat.txt, -b19013.dat.txt
        01_Data/01_Raw/PFAS-WWTP_D11_DrinkingWater/3_0/Census_Tables/Blocks_V_3_0.csv, SDWA_PUB_WATER_SYSTEMS.csv
        01_Data/02_Processed/PFAS-WWTP_D12_Processed_CDL2025_300m_AgClasses_v01.npz (step 07a)
Output: 01_Data/02_Processed/PFAS-WWTP_D09-D12_Processed_BaselineD20W1_v03.xlsx (README; Population_groups; Drinking_water; Cropland)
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
ACS = os.path.join(RAW, "PFAS-WWTP_D10_Census", "acsdt5y2023-{}.dat.txt")
XWALK_CSV = os.path.join(RAW, "PFAS-WWTP_D11_DrinkingWater", "3_0", "Census_Tables", "Blocks_V_3_0.csv")
SDWA_CSV = os.path.join(RAW, "PFAS-WWTP_D11_DrinkingWater", "SDWA_PUB_WATER_SYSTEMS.csv")
CDL_NPZ = os.path.join(PROC, "PFAS-WWTP_D12_Processed_CDL2025_300m_AgClasses_v01.npz")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D09-D12_Processed_BaselineD20W1_v03.xlsx")
D_KM, W_KM = 20, 1.0
STEP_KM = 0.25
TIERS = {"P050": "Dist_start_km", "P075": "Dist_start_km_P075"}


def e(table, *nums):
    return [f"{table}_E{n:03d}" for n in nums]


CHILD = e("B01001", 3, 4, 5, 6, 27, 28, 29, 30)                       # under 18 (male, female)
OLDER = e("B01001", *range(20, 26), *range(44, 50))                     # 65 and over
POP_GROUPS = [  # label, ACS table, numerator columns (or None = universe minus the others in the list), universe column
    ("Children (< 18 years)", "B01001", CHILD, "B01001_E001"),
    ("Adults (18-64 years)", "B01001", None, "B01001_E001"),
    ("Older adults (≥ 65 years)", "B01001", OLDER, "B01001_E001"),
    ("Hispanic", "B03002", e("B03002", 12), "B03002_E001"),
    ("Non-Hispanic White", "B03002", e("B03002", 3), "B03002_E001"),
    ("Non-Hispanic Black", "B03002", e("B03002", 4), "B03002_E001"),
    ("Non-Hispanic Asian", "B03002", e("B03002", 6), "B03002_E001"),
    ("Non-Hispanic American Indian", "B03002", e("B03002", 5), "B03002_E001"),
    ("Non-Hispanic other or multiracial", "B03002", e("B03002", 7, 8, 9), "B03002_E001"),
]
INCOME_TIERS = [  # label, lower and upper bound as a multiple of the U.S. median household income (Pew Research Center)
    ("Low-income", 0, 2 / 3), ("Middle-income", 2 / 3, 2), ("High-income", 2, np.inf)]
SIZE_CLASSES = [("Very small (≤ 500)", 0, 500), ("Small (501-3,300)", 501, 3300), ("Medium (3,301-10,000)", 3301, 10000),
                ("Large (10,001-100,000)", 10001, 100000), ("Very large (> 100,000)", 100001, np.inf)]
CROP_GROUPS = {  # CDL classes
    "Corn": [1, 12, 13],
    "Soybeans": [5],
    "Wheat": [22, 23, 24],
    "Other grains": [3, 4, 21, 25, 27, 28, 29, 30, 39, 205],
    "Cotton": [2],
    "Hay and forage": [36, 37, 58, 59, 60, 224],
    "Fruits, vegetables and nuts": [43, 46, 47, 48, 49, 50, 54, 55, 66, 67, 68, 69, 71, 72, 74, 75, 76, 77, 204,
                                    *range(206, 224), 227, 229, *range(242, 251)],
    "Double crops": [26, 225, 226, 228, *range(230, 242), 254],
    "Fallow and idle": [61],
}
OTHER_CROPS = "Other crops"                         # remaining crop classes (oilseeds, pulses, sugar, tobacco, ...)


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
    """Ellipsoidal Albers equal-area (EPSG:5070, metres) -> longitude, latitude (Snyder 1987), as in step 07."""
    e2 = f * (2 - f)
    ee = np.sqrt(e2)

    def q(phi):
        s = np.sin(phi)
        return (1 - e2) * (s / (1 - e2 * s * s) - np.log((1 - ee * s) / (1 + ee * s)) / (2 * ee))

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
            qq / (1 - e2) - s / (1 - e2 * s * s) + np.log((1 - ee * s) / (1 + ee * s)) / (2 * ee))
    return np.degrees(lon0 + np.arctan2(x, rho0 - y) / n), np.degrees(phi)


# ---------------------------------------------------------------- 1. affected river points within D (as in step 05)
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
trees = {t: cKDTree(pts_xy[pts_d[t] <= D_KM]) for t in TIERS}


def within(xy):
    """Boolean per tier: point within W_KM of a river point at most D_KM downstream."""
    return {t: tr.query(xy, distance_upper_bound=W_KM)[0] <= W_KM for t, tr in trees.items()}


def table(rows, total_label, unit):
    df = pd.DataFrame(rows, columns=["Group", "P050", "P075", "US_total"])
    for t in TIERS:
        df[f"Share_{t}_pct"] = (100 * df[t] / df.US_total).round(2)
    df.insert(1, "Unit", unit)
    df.loc[len(df)] = [total_label, unit, df.P050.sum(), df.P075.sum(), df.US_total.sum(),
                       round(100 * df.P050.sum() / df.US_total.sum(), 2), round(100 * df.P075.sum() / df.US_total.sum(), 2)]
    return df


# ---------------------------------------------------------------- 2. population groups
blk = pd.read_csv(BLOCK_CSV, dtype={"GEOID": str})
hit = within(km_xy(blk.LON.values, blk.LAT.values))
bg = blk.GEOID.str[:12]
aff = pd.DataFrame({t: pd.Series(np.where(hit[t], blk.POP20, 0)).groupby(bg.values).sum() for t in TIERS})
bg_pop = blk.POP20.groupby(bg.values).sum()
acs = {}
for tab in sorted({g[1] for g in POP_GROUPS} | {"B19013"}):
    d = pd.read_csv(ACS.format(tab.lower()), sep="|", dtype={"GEO_ID": str}, low_memory=False)
    d = d[d.GEO_ID.str.startswith("1500000US")]
    d.index = d.GEO_ID.str[9:]
    acs[tab] = d.reindex(bg_pop.index).apply(pd.to_numeric, errors="coerce")
rows = [["Total population", aff.P050.sum(), aff.P075.sum(), bg_pop.sum()]]
for label, tab, num, uni in POP_GROUPS:
    a = acs[tab]
    if num is None:                                   # adults 18-64 = all - children - older adults
        share = ((a[uni] - a[CHILD].sum(axis=1) - a[OLDER].sum(axis=1)) / a[uni])
    else:
        share = a[num].sum(axis=1) / a[uni]
    share = share.where(a[uni] > 0).fillna(0)
    rows.append([label, (aff.P050 * share).sum(), (aff.P075 * share).sum(), (bg_pop * share).sum()])
# income: block groups classified by their median household income (B19013) relative to the U.S. median household
# income (ACS 2019-2023, same table), with the thresholds of the Pew Research Center: low-income < 2/3 of the median,
# middle-income 2/3 to 2 times the median, high-income > 2 times the median
us_median = float(pd.read_csv(ACS.format("b19013"), sep="|", nrows=1).loc[0, "B19013_E001"])
inc = acs["B19013"]["B19013_E001"].where(lambda v: v > 0)
ok = inc.notna()
cuts = [us_median * 2 / 3, us_median * 2]
for label, lo, hi in INCOME_TIERS:
    m = inc.index[ok & (inc >= lo * us_median) & (inc < hi * us_median)]
    rows.append([label, aff.P050.reindex(m).sum(), aff.P075.reindex(m).sum(), bg_pop[m].sum()])
rows.append(["Income not available", aff.P050[~ok].sum(), aff.P075[~ok].sum(), bg_pop[~ok].sum()])
print(f"U.S. median household income ${us_median:,.0f}; thresholds ${cuts[0]:,.0f} and ${cuts[1]:,.0f}")
pop = pd.DataFrame(rows, columns=["Group", "P050", "P075", "US_total"]).round(0)
for t in TIERS:
    pop[f"Share_{t}_pct"] = (100 * pop[t] / pop.US_total).round(2)
pop.insert(1, "Unit", "people")
print("population:", int(pop.P050[0]), int(pop.P075[0]))

# ---------------------------------------------------------------- 3. drinking water systems by size class
sdwa = pd.read_csv(SDWA_CSV, dtype=str, usecols=["PWSID", "PWS_TYPE_CODE", "PWS_ACTIVITY_CODE", "PRIMARY_SOURCE_CODE",
                                                 "POPULATION_SERVED_COUNT"])
sw = sdwa[(sdwa.PWS_TYPE_CODE == "CWS") & (sdwa.PWS_ACTIVITY_CODE == "A") & sdwa.PRIMARY_SOURCE_CODE.isin(["SW", "SWP"])]
sw = sw.drop_duplicates("PWSID").set_index("PWSID")
sw["pop"] = pd.to_numeric(sw.POPULATION_SERVED_COUNT, errors="coerce").fillna(0)
xw = pd.read_csv(XWALK_CSV, usecols=["GEOID20", "PWSID"], dtype=str)
xw = xw[xw.PWSID.isin(sw.index)]
bhit = pd.DataFrame({t: hit[t] for t in TIERS}, index=blk.GEOID.values)
xw = xw[xw.GEOID20.isin(bhit.index)]
sys_hit = bhit.loc[xw.GEOID20.values].set_axis(xw.PWSID.values).groupby(level=0).any()
sw = sw.loc[sys_hit.index]
rows = []
for label, lo, hi in SIZE_CLASSES:
    m = (sw["pop"] >= lo) & (sw["pop"] <= hi)
    rows.append([label, int((sys_hit.P050 & m).sum()), int((sys_hit.P075 & m).sum()), int(m.sum())])
water = table(rows, "All systems", "systems")
water["Population_served_P050"] = [sw["pop"][sys_hit.P050 & (sw["pop"] >= lo) & (sw["pop"] <= hi)].sum()
                                   for _, lo, hi in SIZE_CLASSES] + [sw["pop"][sys_hit.P050].sum()]
water["Population_served_P075"] = [sw["pop"][sys_hit.P075 & (sw["pop"] >= lo) & (sw["pop"] <= hi)].sum()
                                   for _, lo, hi in SIZE_CLASSES] + [sw["pop"][sys_hit.P075].sum()]
print("drinking water systems:", water.P050.iloc[-1], water.P075.iloc[-1])

# ---------------------------------------------------------------- 4. cropland by crop group
del blk, bhit, xw, acs, sdwa
cdl = np.load(CDL_NPZ)
group_of = np.full(256, -1)
names = list(CROP_GROUPS) + [OTHER_CROPS]
other = np.zeros(256, bool)
other[1:62] = other[66:78] = other[204:255] = True
for k, cls in enumerate(CROP_GROUPS.values()):
    group_of[cls] = k
    other[cls] = False
group_of[other] = len(names) - 1
grp = group_of[cdl["cls"]]
keep = grp >= 0
x0, y0, size = float(cdl["x0"]), float(cdl["y0"]), float(cdl["cell"])
row, col = cdl["row"][keep], cdl["col"][keep]
occupied = np.zeros((row.max() + 1, col.max() + 1), bool)                 # 300 m grid
occupied[row, col] = True
r_c, c_c = np.nonzero(occupied)
del occupied
lon, lat = albers_inverse(x0 + (c_c + 0.5) * size, y0 - (r_c + 0.5) * size)
chit = {}
for t, h in within(km_xy(lon, lat)).items():                              # per cell, then per record
    grid = np.zeros((row.max() + 1, col.max() + 1), bool)
    grid[r_c[h], c_c[h]] = True
    chit[t] = grid[row, col]
del lon, lat, r_c, c_c, grid
area = cdl["n"][keep].astype(float) * 900 / 1e6
g = grp[keep]
rows = [[nm, area[chit["P050"] & (g == k)].sum(), area[chit["P075"] & (g == k)].sum(), area[g == k].sum()]
        for k, nm in enumerate(names)]
crop = table(rows, "All cropland", "km2")
crop[["P050", "P075", "US_total"]] = crop[["P050", "P075", "US_total"]].round(1)
print("cropland km2:", crop.P050.iloc[-1], crop.P075.iloc[-1])

# ---------------------------------------------------------------- 5. write
readme = pd.DataFrame({"Item": ["Script", "Scenario", "Population groups", "Drinking water", "Cropland", "Columns"],
                       "Description": [
                           "PFAS-WWTP_D09-D12_09_BaselineD20W1.py",
                           f"Baseline: river reaches up to D = {D_KM} river km downstream of WWTPs with P(high ΣPFAS load) "
                           f">= 0.5 (P050) or >= 0.75 (P075); buffer W = {W_KM:g} km on each side of the river.",
                           "2020 Census block population within the buffer, split into groups by the block-group composition "
                           "of ACS 2019-2023: age (B01001: children < 18, adults 18-64, older adults >= 65), race and "
                           "Hispanic origin (B03002), and income (block groups by median household income, B19013, relative to "
                           f"the U.S. median of ${us_median:,.0f}: low-income < ${cuts[0]:,.0f} (2/3 of the median), "
                           f"middle-income ${cuts[0]:,.0f}-${cuts[1]:,.0f}, high-income > ${cuts[1]:,.0f} (2 times the "
                           "median), thresholds of the Pew Research Center). Block groups without an income estimate: "
                           "'Income not available'.",
                           "Active surface-water community water systems (SW and SWP) with service area within the buffer, by "
                           "EPA size class of population served.",
                           "CDL 2025 cropland (grassland/pasture excluded) within the buffer, by crop group (CDL classes listed "
                           "in the script).",
                           "P050, P075: amount within the buffer; US_total: contiguous-U.S. total of the group; Share_*_pct: "
                           "P050 or P075 as % of US_total."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    pop.to_excel(w, sheet_name="Population_groups", index=False)
    water.to_excel(w, sheet_name="Drinking_water", index=False)
    crop.to_excel(w, sheet_name="Cropland", index=False)
print("written", OUT_XLSX)
