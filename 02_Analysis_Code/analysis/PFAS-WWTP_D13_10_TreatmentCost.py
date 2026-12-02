"""PFAS-WWTP_D13_10_TreatmentCost.py -- cost of PFAS treatment of effluent at WWTPs predicted to have high ΣPFAS loads, and the
downstream exposure (baseline: D = 20 river km, W = 1 km) protected when plants are treated in order of cost-effectiveness.

Treatment alternatives and costs: MPCA / Barr Engineering and Hazen and Sawyer (2023), Evaluation of Current Alternatives and
Estimated Cost Curves for PFAS Removal and Destruction from Municipal Wastewater, Biosolids, Landfill Leachate, and Compost
Contact Water (Appendix E, Tables 1a, 2a, 6a and 6b - WW; Tables 11-1 and 11-2). Four alternatives retained for municipal
effluent, all preceded by tertiary pretreatment (membrane bioreactor retrofit) and with off-site high-temperature
incineration (or, for GAC at >= 10 MGD, on-site reactivation) of spent media:
  1a  GAC                       2a  single-use anion exchange (AIX)
  6a  GAC + AIX in series       6b  reverse osmosis, concentrate to GAC + AIX
Capital (total project cost) and annual O&M are given at 0.1, 1 and 10 MGD. Pretreatment capital = Table 11-1 capital minus
the Alternative 1a capital (5.5, 21.8 and 61.8 million USD); pretreatment O&M is not included in the report.
Costs per plant are interpolated log-log between these flows (extrapolated with the 0.1-1 MGD slope below 0.1 MGD). Above
10 MGD, costs are scaled with the slope between the report's 10 MGD and 300 MGD (Table 11-2, Metro Plant) estimates for
Alternative 1a (capital incl. pretreatment 1,860 million USD, O&M 155 million USD per year at 300 MGD; centre of the
-30%/+50% ranges). 20-year cost = capital + O&M x present-value factor (7%, 20 years) as in the report.
Uncertainty: -30% to +50% (AACE Class 5). Plant flow = CWNS 2022 design flow.

Plants: P(high ΣPFAS load) >= 0.5 (P050) or >= 0.75 (P075) with an outfall to surface water in the 2022 CWNS.
Exposure per plant: river points up to 20 river km downstream of that plant (traced as in step 04), and the census blocks
(population), surface-water community water systems and cropland within 1 km of them (as in step 09).
Priority order: plants ranked by one objective (population, community water systems, private wells or cropland within their
footprint; units shared by several plants of the tier split equally) per dollar of 20-year cost (Alternative 1a); for each
of the four orders, all four receptors are evaluated (4 x 4 curves; diagonal = each receptor in its own optimal order). An exposed block (population, private wells), water system or cropland cell counts as protected once all
high-load plants upstream of it (within 20 km and 1 km) are treated.
Input : 01_Data/02_Processed/PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx (step 04); 01_Data/02_Processed/PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx (design flow);
        01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS/.../HydroRIVERS_v10_na.shp and .dbf; census blocks, SDWIS and service-area crosswalk, CDL
        (as in step 09)
Output: 01_Data/02_Processed/PFAS-WWTP_D13_Processed_TreatmentCostPriority_v05.xlsx
        README; Cost_inputs; Cost_curves (cost per plant vs flow); National_cost (by tier, alternative, flow class);
        State_cost (by tier, state and alternative); Plants (one row per plant: flow, cost by alternative, exposure, rank); Priority_curve (cumulative cost and
        exposure protected by tier, ranking objective and receptor)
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
NATIONAL_XLSX = os.path.join(PROC, "PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx")
SHP = glob.glob(os.path.join(RAW, "PFAS-WWTP_D09_HydroRIVERS", "**", "HydroRIVERS_v10_na.shp"), recursive=True)[0]
BLOCK_CSV = os.path.join(PROC, "PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv")
XWALK_CSV = os.path.join(RAW, "PFAS-WWTP_D11_DrinkingWater", "3_0", "Census_Tables", "Blocks_V_3_0.csv")
SDWA_CSV = os.path.join(RAW, "PFAS-WWTP_D11_DrinkingWater", "SDWA_PUB_WATER_SYSTEMS.csv")
CDL_NPZ = os.path.join(PROC, "PFAS-WWTP_D12_Processed_CDL2025_300m_AgClasses_v01.npz")
WELL_DIR = os.path.join(RAW, "PFAS-WWTP_D15_PrivateWells")        # EPA private-well estimates per 2020 census block (D15)
WELL_CSV = os.path.join(WELL_DIR, "Well_Estimates_2020_Blocks.csv")
WELL_PARTS = sorted(glob.glob(os.path.join(WELL_DIR, "*_Blocks.csv.gz.part*")))
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_TreatmentCostPriority_v05.xlsx")
D_KM, W_KM, STEP_KM = 20, 1.0, 0.25
NOT_CROP = [176]

Q_REF = np.array([0.1, 1.0, 10.0])                    # MGD
ALTS = {  # code: (label, capital without pretreatment, annual O&M; million USD at 0.1, 1, 10 MGD; Appendix E)
    "1a": ("GAC", [1.8, 10.2, 58.5], [0.41, 1.4, 6.4]),
    "2a": ("AIX", [0.8, 9.6, 67.0], [0.49, 1.6, 12.7]),
    "6a": ("GAC + AIX", [2.9, 16.5, 114.1], [0.46, 1.7, 8.7]),
    "6b": ("RO + GAC + AIX", [2.6, 9.8, 94.1], [0.75, 1.7, 11.3]),
}
PRE_CAP = np.array([7.3, 32.0, 120.3]) - np.array(ALTS["1a"][1])     # Table 11-1 capital minus Alternative 1a
CAP_300, OM_300 = 1860.0, 155.0                                     # Table 11-2, 300 MGD, Alternative 1a
RATE, YEARS = 0.07, 20
PV = (1 - (1 + RATE) ** -YEARS) / RATE
LOW, HIGH = 0.7, 1.5
FLOW_CLASSES = [("< 1 MGD", 0, 1), ("1–10 MGD", 1, 10), ("10–100 MGD", 10, 100), ("> 100 MGD", 100, np.inf)]


def km_xy(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area projection in kilometres (same as step 04)."""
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


def loglog(q, qref, vref, slope_hi):
    """Log-log interpolation through (qref, vref); below qref[0] with the first slope, above qref[-1] with slope_hi."""
    lq, lv = np.log(qref), np.log(vref)
    x = np.log(np.asarray(q, float))
    y = np.interp(x, lq, lv)
    s0 = (lv[1] - lv[0]) / (lq[1] - lq[0])
    y = np.where(x < lq[0], lv[0] + s0 * (x - lq[0]), y)
    return np.exp(np.where(x > lq[-1], lv[-1] + slope_hi * (x - lq[-1]), y))


S_CAP = np.log(CAP_300 / (ALTS["1a"][1][2] + PRE_CAP[2])) / np.log(300 / 10)
S_OM = np.log(OM_300 / ALTS["1a"][2][2]) / np.log(300 / 10)


def cost(q, alt):
    """Capital (incl. pretreatment), annual O&M and 20-year present value (million USD) at design flow q (MGD)."""
    _, cap, om = ALTS[alt]
    c = loglog(q, Q_REF, np.array(cap) + PRE_CAP, S_CAP)
    o = loglog(q, Q_REF, np.array(om), S_OM)
    return c, o, c + PV * o


# ---------------------------------------------------------------- 1. plants and costs
plants = pd.read_excel(REACH_XLSX, sheet_name="Start_plants", dtype={"CWNS_ID": str})
plants["CWNS_ID"] = plants.CWNS_ID.str.zfill(11)
flow = pd.read_excel(NATIONAL_XLSX, sheet_name="Predictors_all_plants", usecols=["CWNS_ID", "Design_flow_CWNS_MGD",
                                                                              "Population_served_2020"],
                     dtype={"CWNS_ID": str})
flow["CWNS_ID"] = flow.CWNS_ID.str.zfill(11)
plants = plants[plants.Outfall_to_surface_water].merge(flow, on="CWNS_ID", how="left").reset_index(drop=True)
# Plants with a missing or implausible CWNS design flow (< 20 gallons per person served per day) were screened out before the
# prediction (PFAS-WWTP_D01_03_NationalPrediction.py), so every plant here has a usable flow.
plants["Flow_MGD"] = plants.Design_flow_CWNS_MGD
assert plants.Flow_MGD.notna().all(), "design flow missing"
assert (plants.Flow_MGD * 1e6 / plants.Population_served_2020 >= 20).all(), "design flow below 20 gal per person per day"
plants["Flow_MGD"] = plants.Flow_MGD.clip(lower=0.01)
plants["Tier"] = np.where(plants.P_high >= 0.75, "P075", "P050")
for a in ALTS:
    c, o, t = cost(plants.Flow_MGD, a)
    plants[f"Capital_{a}_MUSD"], plants[f"OM_{a}_MUSD_yr"], plants[f"Cost20_{a}_MUSD"] = c, o, t
print(f"plants with surface-water outfall: {len(plants)} (P >= 0.75: {(plants.Tier == 'P075').sum()}); "
      f"slopes above 10 MGD: capital {S_CAP:.2f}, O&M {S_OM:.2f}")

# ---------------------------------------------------------------- 2. per-plant river points within D (tracing as in step 04)
reach = pd.read_excel(REACH_XLSX, sheet_name="Reaches_Load_PFAS10").set_index("HYRIV_ID")
with open(SHP[:-4] + ".dbf", "rb") as f:
    head = f.read(32)
    n_rec, head_len, rec_len = struct.unpack("<IHH", head[4:12])
    fields, pos = [], 1
    while True:
        d = f.read(32)
        if d[0] == 0x0D:
            break
        fields.append((d[:11].split(b"\x00")[0].decode(), pos, d[16]))
        pos += d[16]
    f.seek(head_len)
    raw = np.frombuffer(f.read(n_rec * rec_len), dtype=f"S{rec_len}").view(np.uint8).reshape(n_rec, rec_len)
attr = {}
for name, start, width in fields:
    if name in ("HYRIV_ID", "NEXT_DOWN", "LENGTH_KM"):
        col = raw[:, start:start + width].copy().view(f"S{width}").ravel()
        attr[name] = pd.to_numeric(pd.Series(col).str.decode("ascii").str.strip(), errors="coerce").values
del raw
rec_id = attr["HYRIV_ID"].astype(np.int64)
next_down = dict(zip(rec_id, attr["NEXT_DOWN"].astype(np.int64)))
length_km = dict(zip(rec_id, attr["LENGTH_KM"]))

geom = {}                                       # HYRIV_ID -> (vertex xy, densified points xy, fraction along reach)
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
        s = np.arange(0, cum[-1] + 1e-9, STEP_KM) if cum[-1] > 0 else np.array([0.0])
        geom[rid] = (xy, cum / max(cum[-1], 1e-9),
                     np.column_stack([np.interp(s, cum, xy[:, 0]), np.interp(s, cum, xy[:, 1])]),
                     s / cum[-1] if cum[-1] > 0 else np.zeros(1))
    offset += 8 + content_len
    rec += 1
del buf

pts_xy, pts_plant = [], []
traced = np.zeros(len(plants), bool)
pxy = km_xy(plants.Longitude, plants.Latitude)
for i, r in plants.iterrows():
    cur = int(r.Snapped_HYRIV_ID)
    if cur not in geom:                          # not snapped, or discharges to a Great Lake / coastal water
        continue
    traced[i] = True
    vxy, vfrac, _, _ = geom[cur]
    iv = np.argmin(np.hypot(*(vxy - pxy[i]).T))
    snap = vfrac[iv]
    d0, d1 = 0.0, length_km[cur] * (1 - snap)
    pts_xy.append(vxy[[iv]])                     # the outfall (nearest vertex) itself
    pts_plant.append(np.array([i]))
    first = True
    while True:
        _, _, sxy, sfrac = geom[cur]
        if first:                                # first reach: only the part below the outfall is downstream of it
            dd = (sfrac - snap) * length_km[cur]
            keep = (sfrac >= snap - 1e-9) & (dd <= D_KM)
        else:
            dd = d0 + sfrac * (d1 - d0)
            keep = dd <= D_KM
        pts_xy.append(sxy[keep])
        pts_plant.append(np.full(keep.sum(), i))
        nxt = next_down.get(cur, 0)
        if d1 >= D_KM or nxt not in geom:
            break
        cur, d0, d1, first = nxt, d1, d1 + length_km[nxt], False
pts_xy, pts_plant = np.vstack(pts_xy), np.concatenate(pts_plant)
plants["Traced"] = traced
ptree = cKDTree(pts_xy)
print(f"traced plants: {traced.sum()}, river points within {D_KM} km: {len(pts_xy):,}")


def pairs(xy):
    """(object index, plant index) pairs: object within W_KM of a river point at most D_KM downstream of the plant."""
    hit = np.nonzero(ptree.query(xy, distance_upper_bound=W_KM)[0] <= W_KM)[0]
    nb = ptree.query_ball_point(xy[hit], r=W_KM)
    obj = np.repeat(hit, [len(v) for v in nb])
    pl = pts_plant[np.concatenate([np.asarray(v, int) for v in nb])]
    return pd.DataFrame({"obj": obj, "plant": pl}).drop_duplicates()


class JoinedParts(io.RawIOBase):
    """Read several files one after another as one stream (the gzip parts of the private-well CSV)."""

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


# ---------------------------------------------------------------- 3. exposure per plant: population, water systems, private wells, cropland
blk = pd.read_csv(BLOCK_CSV, dtype={"GEOID": str}, usecols=["GEOID", "POP20", "LAT", "LON"])
bp = pairs(km_xy(blk.LON.values, blk.LAT.values))
bp["pop"] = blk.POP20.values[bp.obj]
print(f"population within the buffer: {blk.POP20.values[bp.obj.unique()].sum():,.0f}")
wcols = ["GEOID_Block", "Est_Wells_2020"]                          # housing units on private wells, per block
if os.path.exists(WELL_CSV):
    wells = pd.read_csv(WELL_CSV, usecols=wcols, dtype={"GEOID_Block": str})
else:
    wells = pd.read_csv(gzip.GzipFile(fileobj=io.BufferedReader(JoinedParts(WELL_PARTS))), usecols=wcols,
                        dtype={"GEOID_Block": str})
well_n = wells.set_index("GEOID_Block").Est_Wells_2020
bp["wells"] = well_n.reindex(blk.GEOID.values[bp.obj]).fillna(0).values
print(f"private wells within the buffer: {bp.drop_duplicates('obj').wells.sum():,.0f}")
del wells, well_n

sdwa = pd.read_csv(SDWA_CSV, dtype=str, usecols=["PWSID", "PWS_TYPE_CODE", "PWS_ACTIVITY_CODE", "PRIMARY_SOURCE_CODE"])
sw = set(sdwa.loc[(sdwa.PWS_TYPE_CODE == "CWS") & (sdwa.PWS_ACTIVITY_CODE == "A")
                  & sdwa.PRIMARY_SOURCE_CODE.isin(["SW", "SWP"]), "PWSID"])
xw = pd.read_csv(XWALK_CSV, usecols=["GEOID20", "PWSID"], dtype=str)
xw = xw[xw.PWSID.isin(sw)]
hit_geoid = pd.DataFrame({"GEOID20": blk.GEOID.values[bp.obj], "plant": bp.plant.values})
wp = xw.merge(hit_geoid, on="GEOID20")[["PWSID", "plant"]].drop_duplicates()
print(f"surface-water community water systems within the buffer: {wp.PWSID.nunique():,}")
del blk, sdwa, xw, hit_geoid

cdl = np.load(CDL_NPZ)
keep = ~np.isin(cdl["cls"], NOT_CROP)
cell_id = cdl["row"][keep].astype(np.int64) * 20000 + cdl["col"][keep]
cells, inv = np.unique(cell_id, return_inverse=True)
area = np.bincount(inv, weights=cdl["n"][keep].astype(float)) * 900 / 1e6
del cell_id, inv, keep
x0, y0, size = float(cdl["x0"]), float(cdl["y0"]), float(cdl["cell"])
lon, lat = albers_inverse(x0 + (cells % 20000 + 0.5) * size, y0 - (cells // 20000 + 0.5) * size)
cp = pairs(km_xy(lon, lat))
cp["area"] = area[cp.obj]
print(f"cropland within the buffer: {area[cp.obj.unique()].sum():,.1f} km2")
del lon, lat, cells, area

# ---------------------------------------------------------------- 4. per-plant exposure and priority order
bp["share"] = bp["pop"] / bp.groupby("obj").plant.transform("size")
plants["Population"] = bp.groupby("plant")["pop"].sum().reindex(plants.index, fill_value=0)
plants["Population_allocated"] = bp.groupby("plant").share.sum().reindex(plants.index, fill_value=0)
plants["Water_systems"] = wp.groupby("plant").size().reindex(plants.index, fill_value=0)
plants["Private_wells"] = bp.groupby("plant").wells.sum().reindex(plants.index, fill_value=0)
plants["Cropland_km2"] = cp.groupby("plant").area.sum().reindex(plants.index, fill_value=0)

RECEPTORS = (("Population", bp, "pop", "obj"), ("Water_systems", wp, None, "PWSID"), ("Private_wells", bp, "wells", "obj"),
             ("Cropland_km2", cp, "area", "obj"))
curves = []
for tier, sel in (("P050", plants.Traced), ("P075", plants.Traced & (plants.Tier == "P075"))):
    ids = plants.index[sel]
    cost20 = plants.loc[ids, "Cost20_1a_MUSD"]
    data, alloc = {}, {}
    for name, df, val, key in RECEPTORS:
        # exposed units shared by several plants of the tier are split equally among them
        d = df[df.plant.isin(ids)].drop_duplicates([key, "plant"]).copy()
        d["v"] = d[val] if val else 1.0
        d["alloc"] = d.v / d.groupby(key).plant.transform("size")
        data[name] = (d, key)
        alloc[name] = d.groupby("plant").alloc.sum().reindex(ids, fill_value=0)
    for rank_by, *_ in RECEPTORS:
        # plants ranked by the allocated units of one objective per dollar of 20-year cost (Alternative 1a);
        # every receptor is then evaluated in this order (off-diagonal = co-benefits)
        score = alloc[rank_by] / cost20
        order = ids[np.lexsort((cost20.values, -score.values))]      # ties (e.g. no such receptor downstream): cheaper first
        rank = pd.Series(np.arange(1, len(order) + 1), index=order)
        plants[f"Rank_{tier}_{rank_by}"] = rank.reindex(plants.index)
        cum_cost = cost20.loc[order].cumsum().values / 1e3
        for name, *_ in RECEPTORS:
            d, key = data[name]
            d = d.assign(rank=rank.reindex(d.plant).values)
            last = d.groupby(key).agg(rank=("rank", "max"), v=("v", "first"))  # protected once all its plants are treated
            cum = np.bincount(last["rank"].values.astype(int), weights=last.v.values, minlength=len(order) + 1)[1:].cumsum()
            cur = pd.DataFrame({"Tier": tier, "Ranked_by": rank_by, "Receptor": name, "Rank": np.arange(1, len(order) + 1),
                                "CWNS_ID": plants.loc[order, "CWNS_ID"].values, "Flow_MGD": plants.loc[order, "Flow_MGD"].values,
                                "Cum_cost20_1a_BUSD": cum_cost})
            cur["Cum_cost_pct"] = 100 * cur.Cum_cost20_1a_BUSD / cur.Cum_cost20_1a_BUSD.iloc[-1]
            cur["Cum_protected"], cur["Cum_protected_pct"] = cum, 100 * cum / cum[-1]
            curves.append(cur)
            k10 = int(np.searchsorted(cur.Cum_cost_pct.values, 10, side="right"))
            print(f"{tier} ranked by {rank_by:14s} -> {name:14s}: 10% of cost protects {cur.Cum_protected_pct.iloc[k10 - 1]:5.1f}%")
curves = pd.concat(curves, ignore_index=True)

# ---------------------------------------------------------------- 5. national cost and cost curves
rows = []
for tier, sel in (("P050", plants.index), ("P075", plants.index[plants.Tier == "P075"])):
    p = plants.loc[sel]
    for a, (label, *_) in ALTS.items():
        for cname, lo, hi in FLOW_CLASSES:
            m = (p.Flow_MGD >= lo) & (p.Flow_MGD < hi)
            rows.append([tier, a, label, cname, int(m.sum()), p.loc[m, f"Capital_{a}_MUSD"].sum() / 1e3,
                         p.loc[m, f"OM_{a}_MUSD_yr"].sum() / 1e3, p.loc[m, f"Cost20_{a}_MUSD"].sum() / 1e3])
national = pd.DataFrame(rows, columns=["Tier", "Alternative", "Label", "Flow_class", "Plants", "Capital_BUSD",
                                       "OM_BUSD_per_yr", "Cost20_BUSD"])
tot = national.groupby(["Tier", "Alternative", "Label"], as_index=False)[["Plants", "Capital_BUSD", "OM_BUSD_per_yr",
                                                                         "Cost20_BUSD"]].sum()
tot["Flow_class"] = "All"
national = pd.concat([national, tot], ignore_index=True)
national["Cost20_low_BUSD"], national["Cost20_high_BUSD"] = LOW * national.Cost20_BUSD, HIGH * national.Cost20_BUSD
print(tot[["Tier", "Label", "Plants", "Cost20_BUSD"]].round(1).to_string(index=False))

rows = []
for tier, sel in (("P050", plants.index), ("P075", plants.index[plants.Tier == "P075"])):
    p = plants.loc[sel]
    for st, g in p.groupby("State"):
        rows.append([tier, st, len(g), g.Population_served_2020.sum()] + [g[f"Cost20_{a}_MUSD"].sum() / 1e3 for a in ALTS])
state = pd.DataFrame(rows, columns=["Tier", "State", "Plants", "Population_served"] + [f"Cost20_{a}_BUSD" for a in ALTS])
for a in ALTS:                                     # 20-year cost per person served by these plants (USD)
    state[f"Cost20_{a}_USD_per_person"] = 1e9 * state[f"Cost20_{a}_BUSD"] / state.Population_served
print(state[state.Tier == "P050"].sort_values("Cost20_1a_BUSD", ascending=False).head(5).round(1).to_string(index=False))

qg = np.logspace(-2, np.log10(1500), 200)
cc = pd.DataFrame({"Flow_MGD": qg})
for a in ALTS:
    c, o, t = cost(qg, a)
    cc[f"Capital_{a}_MUSD"], cc[f"OM_{a}_MUSD_yr"], cc[f"Cost20_{a}_MUSD"] = c, o, t
inputs = pd.DataFrame([[a, lab, q, cap[k], PRE_CAP[k], om[k], cap[k] + PRE_CAP[k] + PV * om[k]]
                       for a, (lab, cap, om) in ALTS.items() for k, q in enumerate(Q_REF)],
                      columns=["Alternative", "Label", "Flow_MGD", "Capital_MUSD", "Pretreatment_capital_MUSD",
                               "OM_MUSD_per_yr", "Cost20_MUSD"])

# ---------------------------------------------------------------- 6. write
readme = pd.DataFrame({"Item": ["Script", "Costs", "Plants", "Exposure", "Priority", "Sheets"],
                       "Description": [
                           "PFAS-WWTP_D13_10_TreatmentCost.py",
                           "MPCA/Barr & Hazen (2023): Appendix E (Alternatives 1a GAC, 2a AIX, 6a GAC + AIX, 6b RO + GAC + "
                           "AIX for municipal effluent), pretreatment capital from Table 11-1, scaling above 10 MGD from the "
                           f"300 MGD estimate in Table 11-2 (capital slope {S_CAP:.2f}, O&M slope {S_OM:.2f}); 20-year present "
                           f"value at {RATE:.0%}; range -30% to +50%.",
                           "P(high ΣPFAS load) >= 0.5 (P050) or >= 0.75 (P075), outfall to surface water (CWNS 2022); flow = "
                           "CWNS design flow.",
                           f"Census blocks, surface-water community water systems and cropland within {W_KM:g} km of rivers up "
                           f"to {D_KM} river km downstream of each plant.",
                           "Plants ranked by each of the four objectives (allocated units per dollar, Alternative 1a); all four receptors "
                           "evaluated in each order (Ranked_by x Receptor); "
                           "exposure counts as protected when all high-load plants upstream of it are treated.",
                           "Cost_inputs; Cost_curves; National_cost and State_cost (20-year cost, billion USD and USD per person served "
                           "(CWNS 2022 population served), by alternative); Plants; "
                           "Priority_curve."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    inputs.round(3).to_excel(w, sheet_name="Cost_inputs", index=False)
    cc.round(4).to_excel(w, sheet_name="Cost_curves", index=False)
    national.round(3).to_excel(w, sheet_name="National_cost", index=False)
    state.round(3).to_excel(w, sheet_name="State_cost", index=False)
    plants.drop(columns=["Design_flow_CWNS_MGD"]).round(4).to_excel(w, sheet_name="Plants", index=False)
    curves.round(4).to_excel(w, sheet_name="Priority_curve", index=False)
print("written", OUT_XLSX)
