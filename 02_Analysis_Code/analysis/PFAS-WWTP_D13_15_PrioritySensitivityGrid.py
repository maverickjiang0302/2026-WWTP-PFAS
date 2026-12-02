"""PFAS-WWTP_D13_15_PrioritySensitivityGrid.py -- sensitivity of the cost-effectiveness curves of Fig. 5 to the downstream
scenario over the continuous grid of Fig. 3 (step 13): D = 5-50 river km downstream (1-km steps) x W = 0.25-5 km on each
side (0.25-km steps), 920 scenarios; baseline D = 20 km, W = 1 km.

For the high-risk (P >= 0.5) and extreme-risk (P >= 0.75) WWTPs traced on the river network (step 10), each receptor unit (census block for population and
households on private wells, surface-water community water system, 300-m cropland cell) is linked to every WWTP with a river
point (every 0.25 km) within W of it, with the smallest river distance of those points (whole km, rounded up) for each W.
In each scenario and for each of the four objectives, WWTPs are ranked by the allocated objective per dollar of 20-year GAC cost
(units downstream of several WWTPs divided equally; ties cheapest first), and the cumulative share of each receptor protected
(all WWTPs of the tier upstream of it treated) is computed against the cumulative share of cost (0.5% grid), as in Fig. 5:
  Order = "Scenario": WWTPs ranked with the scenario's own receptors;
  Order = "Baseline": WWTPs ranked with the baseline receptors and evaluated with the scenario's receptors.
Rank stability (both tiers; Supplementary Table 12): Spearman rank correlation of the per-WWTP scores (allocated units per dollar) with
the baseline scores, and share of the WWTPs in the first 10% of the cost in the baseline order that are also in the first 10%
in the scenario order.
Input : 01_Data/02_Processed/PFAS-WWTP_D13_Processed_TreatmentCostPriority_v05.xlsx (step 10, sheet Plants)
        01_Data/02_Processed/PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx (step 04) and HydroRIVERS v1.0 (D09)
        01_Data/02_Processed/PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv (step 05a)
        01_Data/01_Raw/PFAS-WWTP_D11_DrinkingWater/ (SDWA_PUB_WATER_SYSTEMS.csv; 3_0/Census_Tables/Blocks_V_3_0.csv)
        01_Data/01_Raw/PFAS-WWTP_D15_PrivateWells/ (EPA 2020 private-well estimates by census block)
        01_Data/02_Processed/PFAS-WWTP_D12_Processed_CDL2025_300m_AgClasses_v01.npz (step 07a)
Output: 01_Data/02_Processed/PFAS-WWTP_D13_Processed_PrioritySensitivityGrid_v04.xlsx
        (README; Band: min, median and max over the 920 scenarios per tier; Marked_points: every scenario at 10, 25 and 50% of the cost;
        Rank_stability: every scenario and tier)
"""
import glob
import gzip
import io
import os
import struct

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr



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
PRIORITY_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_TreatmentCostPriority_v05.xlsx")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D13_Processed_PrioritySensitivityGrid_v04.xlsx")
D_LIST = np.arange(5, 51)                            # river km
W_LIST = np.round(np.arange(0.25, 5.001, 0.25), 2)  # km
NW, NONE, BASE = len(W_LIST), 255, (20, 1.0)
D_MAX, STEP_KM = int(D_LIST.max()), 0.25
NOT_CROP = [176]
CHUNK = 100_000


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



# ---------------------------------------------------------------- 1. plants (traced WWTPs of step 10)
plants = pd.read_excel(PRIORITY_XLSX, sheet_name="Plants", dtype={"CWNS_ID": str})
plants = plants[plants.Traced].reset_index(drop=True)   # high-risk tier only
D_KM = D_MAX
# ---------------------------------------------------------------- 2. river points up to D_MAX km downstream, with river distance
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

pts_xy, pts_plant, pts_dd = [], [], []
pxy = km_xy(plants.Longitude, plants.Latitude)
for i, r in plants.iterrows():
    cur = int(r.Snapped_HYRIV_ID)
    vxy, vfrac, _, _ = geom[cur]
    iv = np.argmin(np.hypot(*(vxy - pxy[i]).T))
    snap = vfrac[iv]
    d0, d1 = 0.0, length_km[cur] * (1 - snap)
    pts_xy.append(vxy[[iv]]); pts_plant.append(np.array([i])); pts_dd.append(np.zeros(1))       # the outfall itself
    first = True
    while True:
        _, _, sxy, sfrac = geom[cur]
        if first:                                # first reach: only the part below the outfall is downstream of it
            dd = (sfrac - snap) * length_km[cur]
            keep = (sfrac >= snap - 1e-9) & (dd <= D_MAX)
        else:
            dd = d0 + sfrac * (d1 - d0)
            keep = dd <= D_MAX
        pts_xy.append(sxy[keep]); pts_plant.append(np.full(keep.sum(), i)); pts_dd.append(dd[keep])
        nxt = next_down.get(cur, 0)
        if d1 >= D_MAX or nxt not in geom:
            break
        cur, d0, d1, first = nxt, d1, d1 + length_km[nxt], False
pts_xy, pts_plant, pts_dd = np.vstack(pts_xy), np.concatenate(pts_plant), np.concatenate(pts_dd)
pts_code = np.ceil(pts_dd - 1e-9).clip(0, NONE).astype(np.uint8)    # whole km, rounded up (as step 13)
tree = cKDTree(pts_xy)
NP = len(plants)
print(f"traced plants: {NP}, river points within {D_MAX} km: {len(pts_xy):,}")


def pair_codes(xy):
    """Object-plant pairs within W_max: obj (int64), plant (int32) and uint8 codes (n pairs x NW) = smallest river distance
    of the plant's river points within W_LIST[k] of the object (NONE if none). Sorted by obj."""
    O, P, C = [], [], []
    wmax = W_LIST[-1]
    for s in range(0, len(xy), CHUNK):
        sub = xy[s:s + CHUNK]
        hit = np.nonzero(tree.query(sub, distance_upper_bound=wmax + 1e-9)[0] <= wmax)[0]
        if not len(hit):
            continue
        nb = tree.query_ball_point(sub[hit], r=wmax)
        obj = np.repeat(hit, [len(v) for v in nb])
        pt = np.concatenate([np.asarray(v, int) for v in nb])
        lvl = (np.ceil(np.hypot(*(tree.data[pt] - sub[obj]).T) / 0.25 - 1e-9) - 1).clip(0, NW - 1).astype(np.int64)
        pair = obj.astype(np.int64) * NP + pts_plant[pt]
        up, pinv = np.unique(pair, return_inverse=True)
        m = np.full(len(up) * NW, NONE, np.uint8)
        np.minimum.at(m, pinv * NW + lvl, pts_code[pt])
        m = np.minimum.accumulate(m.reshape(len(up), NW), axis=1)
        O.append(up // NP + s); P.append((up % NP).astype(np.int32)); C.append(m)
        del nb, obj, pt, lvl, pair, pinv
    return np.concatenate(O), np.concatenate(P), np.vstack(C)


# ---------------------------------------------------------------- 3. receptor pairs
blk = pd.read_csv(BLOCK_CSV, dtype={"GEOID": str}, usecols=["GEOID", "POP20", "LAT", "LON"])
b_obj, b_pl, b_code = pair_codes(km_xy(blk.LON.values, blk.LAT.values))
print(f"blocks: {len(b_obj):,} pairs")
wcols = ["GEOID_Block", "Est_Wells_2020"]
if os.path.exists(WELL_CSV):
    wells = pd.read_csv(WELL_CSV, usecols=wcols, dtype={"GEOID_Block": str})
else:
    wells = pd.read_csv(gzip.GzipFile(fileobj=io.BufferedReader(JoinedParts(WELL_PARTS))), usecols=wcols,
                        dtype={"GEOID_Block": str})
blk_wells = wells.set_index("GEOID_Block").Est_Wells_2020.reindex(blk.GEOID.values).fillna(0).values
blk_pop = blk.POP20.values.astype(float)
sdwa = pd.read_csv(SDWA_CSV, dtype=str, usecols=["PWSID", "PWS_TYPE_CODE", "PWS_ACTIVITY_CODE", "PRIMARY_SOURCE_CODE"])
sw = set(sdwa.loc[(sdwa.PWS_TYPE_CODE == "CWS") & (sdwa.PWS_ACTIVITY_CODE == "A")
                  & sdwa.PRIMARY_SOURCE_CODE.isin(["SW", "SWP"]), "PWSID"])
xw = pd.read_csv(XWALK_CSV, usecols=["GEOID20", "PWSID"], dtype=str)
xw = xw[xw.PWSID.isin(sw)].drop_duplicates()
pos = pd.Series(np.arange(len(blk)), index=blk.GEOID.values)
xw_blk = pos.reindex(xw.GEOID20.values).values
ok = ~np.isnan(xw_blk)
xw_blk, xw_pws = xw_blk[ok].astype(np.int64), pd.factorize(xw.PWSID.values[ok])[0]
# community water system - plant pairs: smallest code over the blocks of the service area
bstart = np.searchsorted(b_obj, xw_blk, side="left")
bend = np.searchsorted(b_obj, xw_blk, side="right")
cnt = bend - bstart
rep_pws = np.repeat(xw_pws, cnt)
rep_idx = np.concatenate([np.arange(a, b) for a, b in zip(bstart[cnt > 0], bend[cnt > 0])]) if cnt.sum() else np.array([], int)
key = rep_pws.astype(np.int64) * NP + b_pl[rep_idx]
uk, kinv = np.unique(key, return_inverse=True)
s_code = np.full((len(uk), NW), NONE, np.uint8)
np.minimum.at(s_code, kinv, b_code[rep_idx])
s_obj, s_pl = uk // NP, (uk % NP).astype(np.int32)
print(f"community water systems: {len(s_obj):,} pairs")
del wells, sdwa, blk, xw, pos, rep_pws, rep_idx, key, kinv

cdl = np.load(CDL_NPZ)
keep = ~np.isin(cdl["cls"], NOT_CROP)
cell_id = cdl["row"][keep].astype(np.int64) * 20000 + cdl["col"][keep]
cells, inv = np.unique(cell_id, return_inverse=True)
area = np.bincount(inv, weights=cdl["n"][keep].astype(float)) * 900 / 1e6
x0, y0, size = float(cdl["x0"]), float(cdl["y0"]), float(cdl["cell"])
lon, lat = albers_inverse(x0 + (cells % 20000 + 0.5) * size, y0 - (cells // 20000 + 0.5) * size)
del cell_id, inv, keep, cdl
c_obj, c_pl, c_code = pair_codes(km_xy(lon, lat))
print(f"cropland cells: {len(c_obj):,} pairs")
del lon, lat

RECS = ["Population", "Water_systems", "Private_wells", "Cropland_km2"]
PAIRS = {"Population": (b_obj, b_pl, b_code, blk_pop), "Water_systems": (s_obj, s_pl, s_code, np.ones(s_obj.max() + 1)),
         "Private_wells": (b_obj, b_pl, b_code, blk_wells), "Cropland_km2": (c_obj, c_pl, c_code, area)}

# ---------------------------------------------------------------- 4. curves per scenario, tier, objective and receptor
TIERS = ["P050", "P075"]
IS75 = (plants.Tier == "P075").values
SEL = {"P050": np.ones(NP, bool), "P075": IS75}
LOC = {t: np.cumsum(SEL[t]) - 1 for t in TIERS}                 # plant index -> index within the tier
COST = {t: plants.Cost20_1a_MUSD.values[SEL[t]] for t in TIERS}
GRID = np.round(np.arange(0, 100.001, 0.5), 1)
MARKS = [10, 25, 50]
MI = [int(np.where(GRID == m)[0][0]) for m in MARKS]


def scenario(D, k):
    """Per tier and receptor: (obj, plant within tier, value) of the pairs in the scenario (sorted by obj) and the score
    (allocated units per million USD) per WWTP of the tier; units are shared among the WWTPs of the tier only."""
    rec, sc = {t: {} for t in TIERS}, {t: {} for t in TIERS}
    for name, (o, p, c, val) in PAIRS.items():
        inD = c[:, k] <= D
        for t in TIERS:
            m = inD & SEL[t][p]
            o_, p_ = o[m], LOC[t][p[m]]
            n = np.bincount(o_, minlength=len(val))
            v = val[o_]
            rec[t][name] = (o_, p_, v)
            sc[t][name] = np.bincount(p_, weights=v / n[o_], minlength=len(COST[t])) / COST[t]
    return rec, sc


def order_of(score, c):
    return np.lexsort((c, -score))                                 # ties (none of the objective): cheaper first


def curve(o_, p_, v, order, c):
    npl = len(c)
    rank = np.empty(npl, np.int64)
    rank[order] = np.arange(1, npl + 1)
    if not len(o_):
        return np.zeros(len(GRID))
    start = np.r_[0, np.flatnonzero(np.diff(o_)) + 1]
    last = np.maximum.reduceat(rank[p_], start)
    cum = np.bincount(last, weights=v[start], minlength=npl + 1)[1:].cumsum()
    xs = 100 * c[order].cumsum() / c.sum()
    kk = np.searchsorted(xs, GRID + 1e-9, side="right")
    return np.where(kk > 0, 100 * cum[np.maximum(kk - 1, 0)] / max(cum[-1], 1e-12), 0.0)


def top10(x, c):
    o = np.argsort(-x, kind="stable")
    return set(o[np.cumsum(c[o]) / c.sum() <= 0.10])


for name, (o, p, c, val) in PAIRS.items():       # pairs must be sorted by obj for reduceat
    assert np.all(np.diff(o) >= 0), name
kb = int(np.where(W_LIST == BASE[1])[0][0])
jb = int(np.where(D_LIST == BASE[0])[0][0])
_, base_sc = scenario(BASE[0], kb)
base_order = {t: {by: order_of(base_sc[t][by], COST[t]) for by in RECS} for t in TIERS}
curves = np.zeros((2, 2, len(W_LIST), len(D_LIST), 4, 4, len(GRID)), np.float32)  # tier, order, W, D, ranked by, receptor, grid
stab = []
for k, W in enumerate(W_LIST):
    for j, D in enumerate(D_LIST):
        rec, sc = scenario(D, k)
        for ti, t in enumerate(TIERS):
            for r in RECS:
                b = base_sc[t][r]
                tb, ts = top10(b, COST[t]), top10(sc[t][r], COST[t])
                stab.append((t, r, int(D), float(W), spearmanr(b, sc[t][r]).statistic, 100 * len(tb & ts) / max(len(tb), 1)))
            for a, by in enumerate(RECS):
                own = order_of(sc[t][by], COST[t])
                for b, r in enumerate(RECS):
                    curves[ti, 0, k, j, a, b] = curve(*rec[t][r], own, COST[t])
                    curves[ti, 1, k, j, a, b] = curve(*rec[t][r], base_order[t][by], COST[t])
    print(f"W = {W} km done", flush=True)

# check: baseline scenario reproduces Fig. 5 (step 10)
ref = pd.read_excel(PRIORITY_XLSX, sheet_name="Priority_curve")
for ti, t in enumerate(TIERS):
    for a, by in enumerate(RECS):
        g = ref[(ref.Tier == t) & (ref.Ranked_by == by) & (ref.Receptor == by)]
        y10 = g[g.Cum_cost_pct <= 10].Cum_protected_pct.iloc[-1]
        print(f"baseline {t} {by}: grid {curves[ti, 0, kb, jb, a, a, MI[0]]:.1f} vs step 10 {y10:.1f}")

band, marks = [], []
for ti, t in enumerate(TIERS):
    for oi, oname in enumerate(["Scenario", "Baseline"]):
        for a, by in enumerate(RECS):
            for b, r in enumerate(RECS):
                c = curves[ti, oi, :, :, a, b].reshape(-1, len(GRID))
                band.append(pd.DataFrame({"Tier": t, "Order": oname, "Ranked_by": by, "Receptor": r, "Cost_share_pct": GRID,
                                          "min": c.min(0), "median": np.median(c, 0), "max": c.max(0),
                                          "Baseline": curves[ti, oi, kb, jb, a, b]}))
                for k, W in enumerate(W_LIST):
                    for j, D in enumerate(D_LIST):
                        for m, i in zip(MARKS, MI):
                            marks.append((t, oname, int(D), float(W), by, r, m, float(curves[ti, oi, k, j, a, b, i])))
band = pd.concat(band, ignore_index=True)
marks = pd.DataFrame(marks, columns=["Tier", "Order", "D_km", "W_km", "Ranked_by", "Receptor", "Cost_share_pct", "Protected_pct"])
mk = marks.pivot_table(index=["Tier", "D_km", "W_km", "Ranked_by", "Receptor", "Cost_share_pct"], columns="Order",
                       values="Protected_pct").reset_index()
mk["Loss_pp"] = mk.Scenario - mk.Baseline
diag = mk[mk.Ranked_by == mk.Receptor]
print(diag.groupby(["Tier", "Receptor", "Cost_share_pct"]).Scenario.agg(["min", "median", "max"]).round(1))
print(diag.groupby(["Tier", "Receptor", "Cost_share_pct"]).Loss_pp.agg(["median", "max"]).round(1))
key = ["Tier", "D_km", "W_km", "Receptor", "Cost_share_pct"]
own = mk[mk.Ranked_by == mk.Receptor].set_index(key).Scenario
oth = mk[mk.Ranked_by != mk.Receptor].groupby(key).Scenario.max()
print("margin over other orders (pp):", (own - oth).groupby(level=["Tier", "Receptor", "Cost_share_pct"]).min().round(1).to_string())
stab = pd.DataFrame(stab, columns=["Tier", "Receptor", "D_km", "W_km", "Spearman_rho", "Top10_overlap_pct"])
print(stab.groupby(["Tier", "Receptor"])[["Spearman_rho", "Top10_overlap_pct"]].agg(["min", "median", "max"]).round(2).to_string())
readme = pd.DataFrame({"Item": ["Script", "Scenarios", "Tier", "Order", "Band", "Marked_points", "Rank_stability"], "Description": [
    "PFAS-WWTP_D13_15_PrioritySensitivityGrid.py",
    "D = 5-50 river km downstream (1-km steps) x W = 0.25-5 km on each side (0.25-km steps), 920 scenarios; baseline D = 20 km, W = 1 km.",
    "P050: high-risk WWTPs (P >= 0.5); P075: extreme-risk WWTPs (P >= 0.75); traced on the river network. Receptors are shared "
    "among and protected by the WWTPs of the tier only.",
    "Scenario: WWTPs ranked with the scenario's receptors; Baseline: ranked with the baseline receptors and evaluated with "
    "the scenario's receptors.",
    "Minimum, median and maximum over the 920 scenarios of the cumulative share protected (%) on a 0.5% grid of the cumulative "
    "share of 20-year GAC cost; Baseline = baseline scenario.",
    "Every scenario at 10, 25 and 50% of the cost; Loss_pp = Scenario - Baseline (percentage points).",
    "Per scenario and tier: Spearman rank correlation of the per-WWTP scores with the baseline scores; Top10_overlap_pct = share "
    "of the WWTPs in the first 10% of the cost in the baseline order that are also in the first 10% in the scenario order."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as wr:
    readme.to_excel(wr, sheet_name="README", index=False)
    band.round(3).to_excel(wr, sheet_name="Band", index=False)
    mk.round(3).to_excel(wr, sheet_name="Marked_points", index=False)
    stab.round(4).to_excel(wr, sheet_name="Rank_stability", index=False)
print("written", OUT_XLSX)
