"""PFAS-WWTP_D09-D15_13_ScenarioGroupsGrid.py -- composition of the population, community water systems, private wells and
cropland downstream of high-load WWTPs over the continuous scenario space of Fig. 2c-j (Fig. 3; Supplementary Table 11).

Scenarios: every combination of downstream distance D = 5-50 river km (1 km steps) and buffer width W = 0.25-5 km on each
side of the river (0.25 km steps): 46 x 20 = 920 scenarios; baseline D = 20 km, W = 1 km (Supplementary Fig. 15, step 09).
River points every 0.25 km with their river distance from the nearest WWTP of the tier upstream (as in steps 05-09). For
every object (census block, cropland cell) and every W, the smallest river distance among the river points within W is
recorded (rounded up to whole km); the object lies in scenario (D, W) when that distance is at most D. Groups, national
totals and community water systems (hit when any block of the service area is hit) as in step 09; households on
private wells by Census region as in step 06b.
Input : as steps 09 and 06b
Output: 01_Data/02_Processed/PFAS-WWTP_D09-D15_Processed_ScenarioGroupsGrid_v03.xlsx (README; Summary; Groups_long)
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
REF = os.path.join(PROJ, "01_Data", "03_Reference")       # external reference data
FIGS = os.path.join(PROJ, "04_Figures")                   # final figures
REACH_XLSX = os.path.join(PROC, "PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx")
SHP = glob.glob(os.path.join(RAW, "PFAS-WWTP_D09_HydroRIVERS", "**", "HydroRIVERS_v10_na.shp"), recursive=True)[0]
BLOCK_CSV = os.path.join(PROC, "PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv")
ACS = os.path.join(RAW, "PFAS-WWTP_D10_Census", "acsdt5y2023-{}.dat.txt")
XWALK_CSV = os.path.join(RAW, "PFAS-WWTP_D11_DrinkingWater", "3_0", "Census_Tables", "Blocks_V_3_0.csv")
SDWA_CSV = os.path.join(RAW, "PFAS-WWTP_D11_DrinkingWater", "SDWA_PUB_WATER_SYSTEMS.csv")
CDL_NPZ = os.path.join(PROC, "PFAS-WWTP_D12_Processed_CDL2025_300m_AgClasses_v01.npz")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D09-D15_Processed_ScenarioGroupsGrid_v03.xlsx")
WELL_DIR = os.path.join(RAW, "PFAS-WWTP_D15_PrivateWells")
WELL_CSV = os.path.join(WELL_DIR, "Well_Estimates_2020_Blocks.csv")
WELL_PARTS = sorted(glob.glob(os.path.join(WELL_DIR, "*_Blocks.csv.gz.part*")))
D_LIST = np.arange(5, 51)                            # river km (integers)
W_LIST = np.round(np.arange(0.25, 5.001, 0.25), 2)  # km
BASE = (20, 1.0)
NW, NONE = len(W_LIST), 255
CHUNK = 30_000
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


EXCLUDE = {"AK", "HI", "PR"}                               # contiguous U.S. + DC, as the rest of the analysis
REGIONS = {  # U.S. Census Bureau regions
    "Northeast": ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"],
    "Midwest": ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"],
    "South": ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV", "AL", "KY", "MS", "TN", "AR", "LA", "OK", "TX"],
    "West": ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "CA", "OR", "WA"]}
STATE_REGION = {s: r for r, ss in REGIONS.items() for s in ss}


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
sel = np.isfinite(pts_d["P050"]) & (pts_d["P050"] <= D_LIST.max())        # P075 points are a subset
tree = cKDTree(pts_xy[sel])
pdd = {t: np.ceil(np.where(np.isfinite(v[sel]), v[sel], 999)).clip(0, NONE).astype(np.uint8) for t, v in pts_d.items()}
del pts_xy, pts_d
print(f"river points within {D_LIST.max()} km: {sel.sum():,}")


def min_dd(xy):
    """Per tier: uint8 array (n objects x NW): smallest river distance (whole km, rounded up) of the affected river points
    within W_LIST[k] of the object (NONE if none)."""
    out = {t: np.full((len(xy), NW), NONE, np.uint8) for t in TIERS}
    wmax = W_LIST[-1]
    for s in range(0, len(xy), CHUNK):
        sub = xy[s:s + CHUNK]
        hit = np.nonzero(tree.query(sub, distance_upper_bound=wmax + 1e-9)[0] <= wmax)[0]
        if not len(hit):
            continue
        nb = tree.query_ball_point(sub[hit], r=wmax)
        obj = np.repeat(hit, [len(v) for v in nb])
        pt = np.concatenate([np.asarray(v, int) for v in nb])
        lvl = (np.ceil(np.hypot(*(tree.data[pt] - sub[obj]).T) / 0.25) - 1).clip(0, NW - 1).astype(np.int64)
        for t in TIERS:
            df = pd.DataFrame({"k": obj * NW + lvl, "d": pdd[t][pt]}).groupby("k").d.min()
            m = np.full(len(sub) * NW, NONE, np.uint8)
            m[df.index.values] = df.values
            m = np.minimum.accumulate(m.reshape(len(sub), NW), axis=1)      # within W also means within larger W
            out[t][s:s + len(sub)] = m
    return out


rows = []


def tally(cat, labels, codes, weights, us_totals):
    """Add rows for every tier, W and D: sum of weights (columns = groups) of objects whose code at W is <= D."""
    for t in TIERS:
        for k, W in enumerate(W_LIST):
            c = codes[t][:, k].astype(np.int64)
            for j, lab in enumerate(labels):
                cum = np.cumsum(np.bincount(c, weights=weights[:, j], minlength=NONE + 1))
                for D in D_LIST:
                    rows.append((int(D), float(W), t, cat, lab, float(cum[D]), float(us_totals[j])))


# ---------------------------------------------------------------- 2. population groups and community water systems (blocks)
blk = pd.read_csv(BLOCK_CSV, dtype={"GEOID": str})
bcode = min_dd(km_xy(blk.LON.values, blk.LAT.values))
print("blocks done")
bg = blk.GEOID.str[:12].values
bg_pop = blk.POP20.groupby(bg).sum()
acs = {}
for tab in sorted({g[1] for g in POP_GROUPS} | {"B19013"}):
    d = pd.read_csv(ACS.format(tab.lower()), sep="|", dtype={"GEO_ID": str}, low_memory=False)
    d = d[d.GEO_ID.str.startswith("1500000US")]
    d.index = d.GEO_ID.str[9:]
    acs[tab] = d.reindex(bg_pop.index).apply(pd.to_numeric, errors="coerce")
labels, wcols = ["Total population"], [blk.POP20.values.astype(float)]
for label, tab, num, uni in POP_GROUPS:
    a = acs[tab]
    s = ((a[uni] - a[CHILD].sum(axis=1) - a[OLDER].sum(axis=1)) / a[uni]) if num is None else a[num].sum(axis=1) / a[uni]
    s = s.where(a[uni] > 0).fillna(0)
    labels.append(label)
    wcols.append(blk.POP20.values * s.reindex(bg).values)
us_median = float(pd.read_csv(ACS.format("b19013"), sep="|", nrows=1).loc[0, "B19013_E001"])
inc = acs["B19013"]["B19013_E001"].where(lambda v: v > 0)
for label, lo, hi in INCOME_TIERS:
    ok = (inc.notna() & (inc >= lo * us_median) & (inc < hi * us_median)).reindex(bg).fillna(False).values
    labels.append(label)
    wcols.append(np.where(ok, blk.POP20.values, 0.0))
Wt = np.column_stack(wcols)
tally("Population", labels, bcode, Wt, Wt.sum(axis=0))
del Wt, wcols, acs

sdwa = pd.read_csv(SDWA_CSV, dtype=str, usecols=["PWSID", "PWS_TYPE_CODE", "PWS_ACTIVITY_CODE", "PRIMARY_SOURCE_CODE",
                                                 "POPULATION_SERVED_COUNT"])
sw = sdwa[(sdwa.PWS_TYPE_CODE == "CWS") & (sdwa.PWS_ACTIVITY_CODE == "A") & sdwa.PRIMARY_SOURCE_CODE.isin(["SW", "SWP"])]
sw = sw.drop_duplicates("PWSID").set_index("PWSID")
sw["pop"] = pd.to_numeric(sw.POPULATION_SERVED_COUNT, errors="coerce").fillna(0)
xw = pd.read_csv(XWALK_CSV, usecols=["GEOID20", "PWSID"], dtype=str)
xw = xw[xw.PWSID.isin(sw.index)]
geo_pos = pd.Series(np.arange(len(blk)), index=blk.GEOID.values)
xw = xw[xw.GEOID20.isin(geo_pos.index)]
sw = sw.loc[sw.index.isin(xw.PWSID.unique())]               # systems with a service area in the crosswalk (as step 09)
pos = geo_pos.loc[xw.GEOID20.values].values
scode = {t: pd.DataFrame(bcode[t][pos]).groupby(xw.PWSID.values).min().reindex(sw.index).values.astype(np.uint8)
         for t in TIERS}                                     # system hit when any of its blocks is hit
size_w = np.column_stack([((sw["pop"] >= lo) & (sw["pop"] <= hi)).values.astype(float) for _, lo, hi in SIZE_CLASSES])
tally("Community water systems", [s[0] for s in SIZE_CLASSES], scode, size_w, size_w.sum(axis=0))
del sdwa, xw, scode
print("population and community water systems done")

# ---------------------------------------------------------------- 3. households on private wells by Census region
cols = ["State", "GEOID_Block", "Est_Wells_2020"]
if os.path.exists(WELL_CSV):
    wells = pd.read_csv(WELL_CSV, usecols=cols, dtype={"State": str, "GEOID_Block": str})
else:
    wells = pd.read_csv(gzip.GzipFile(fileobj=io.BufferedReader(JoinedParts(WELL_PARTS))), usecols=cols,
                        dtype={"State": str, "GEOID_Block": str})
wells = wells[~wells.State.isin(EXCLUDE)]
wells["Region"] = wells.State.map(STATE_REGION)
us_region = wells.groupby("Region").Est_Wells_2020.sum()
wells = wells[(wells.Est_Wells_2020 > 0) & wells.GEOID_Block.isin(geo_pos.index)]
wpos = geo_pos.loc[wells.GEOID_Block.values].values
regs = list(REGIONS)
ww = np.column_stack([np.where(wells.Region.values == r, wells.Est_Wells_2020.values, 0.0) for r in regs])
tally("Private wells", regs, {t: bcode[t][wpos] for t in TIERS}, ww, us_region.reindex(regs).values)
print("private wells done")
del blk, wells, bcode, geo_pos

# ---------------------------------------------------------------- 4. cropland by crop group
cdl = np.load(CDL_NPZ)
group_of = np.full(256, -1, np.int8)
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
area = cdl["n"][keep].astype(np.float32) * 900 / 1e6
g = grp[keep]
del cdl, grp, keep
shape = (int(row.max()) + 1, int(col.max()) + 1)
cell = np.full(shape, -1, np.int32)                          # 300 m grid -> cell index
cell[row, col] = 0
r_c, c_c = np.nonzero(cell >= 0)
cell[r_c, c_c] = np.arange(len(r_c), dtype=np.int32)
ci = cell[row, col]
del cell, row, col
ncell = len(r_c)
area_cg = np.zeros((ncell, len(names)), np.float32)          # cropland area per cell and crop group
for k in range(len(names)):
    m = g == k
    area_cg[:, k] = np.bincount(ci[m], weights=area[m], minlength=ncell)
us_area = area_cg.sum(axis=0, dtype=np.float64)
del ci, area, g
cxy = np.empty((ncell, 2))
for s in range(0, ncell, 2_000_000):
    lon, lat = albers_inverse(x0 + (c_c[s:s + 2_000_000] + 0.5) * size, y0 - (r_c[s:s + 2_000_000] + 0.5) * size)
    cxy[s:s + 2_000_000] = km_xy(lon, lat)
del r_c, c_c
ccode = min_dd(cxy)
del cxy
tally("Cropland", names, ccode, area_cg, us_area)
print("cropland done")

# ---------------------------------------------------------------- 5. shares and summary
df = pd.DataFrame(rows, columns=["D_km", "W_km", "Tier", "Category", "Group", "Value", "US_total"])
keys = ["D_km", "W_km", "Tier", "Category"]
tot = df[df.Group == "Total population"].set_index(keys)[["Value", "US_total"]]
tot = pd.concat([df[(df.Group != "Total population") & (df.Category != "Population")].groupby(keys)[["Value", "US_total"]].sum(), tot])
df = df[df.Group != "Total population"].join(tot.rename(columns={"Value": "Affected_total", "US_total": "US_category_total"}), on=keys)
df["Share_affected_pct"] = 100 * df.Value / df.Affected_total
df["Share_US_pct"] = 100 * df.US_total / df.US_category_total
df["Difference_pp"] = df.Share_affected_pct - df.Share_US_pct
base = df[(df.D_km == BASE[0]) & (df.W_km == BASE[1])].set_index(["Tier", "Category", "Group"])
summ = []
for (t, cat, grpn), g_ in df.groupby(["Tier", "Category", "Group"], sort=False):
    b = base.loc[(t, cat, grpn)]
    same = np.sign(g_.Difference_pp) == np.sign(b.Difference_pp)
    summ.append({"Tier": t, "Category": cat, "Group": grpn, "US_share_pct": round(b.Share_US_pct, 1),
                 "Baseline_share_pct": round(b.Share_affected_pct, 1), "Min_share_pct": round(g_.Share_affected_pct.min(), 1),
                 "Max_share_pct": round(g_.Share_affected_pct.max(), 1),
                 "Same_direction_pct": round(100 * same.mean(), 1), "Baseline_value": round(b.Value, 1)})
summ = pd.DataFrame(summ)
print(summ.to_string(index=False))
readme = pd.DataFrame({"Item": ["Script", "Scenarios", "Shares", "Summary"], "Description": [
    "PFAS-WWTP_D09-D15_13_ScenarioGroupsGrid.py",
    "D = 5-50 river km downstream (1 km steps) x W = 0.25-5 km on each side (0.25 km steps): 920 scenarios; "
    "baseline D = 20 km, W = 1 km.",
    "Share_affected_pct = group share of the affected total of its category; Share_US_pct = group share in the "
    "contiguous United States; Difference_pp = difference.",
    "Baseline share, minimum and maximum share over the 920 scenarios, and percentage of scenarios in which the group "
    "is over- or under-represented in the same direction as in the baseline."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    summ.to_excel(w, sheet_name="Summary", index=False)
    df.round(4).to_excel(w, sheet_name="Groups_long", index=False)
print("written", OUT_XLSX)
