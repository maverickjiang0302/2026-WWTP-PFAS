"""PFAS-WWTP_D09_04_DownstreamReaches.py -- river reaches downstream of WWTPs predicted to have high PFAS loads.

Step 1 of the population / drinking water / cropland / critical habitat analysis: find WHERE the affected rivers are.
Step 5 (later) buffers these reaches and counts people, drinking water systems, cropland and critical habitat.

Start plants : predicted probability of high ΣPFAS load >= 0.5 (ΣPFAS load model, PFAS-WWTP_D01_03_NationalPrediction.py)
               AND an "Outfall To Surface Waters" discharge in the 2022 CWNS (plants that only send effluent to another
               facility, reuse it, evaporate it, inject it or discharge to the ocean are not traced).
               P >= 0.75 plants are a subset; every reach keeps the highest probability of the plants upstream of it, so
               the 0.75 tier can be selected later without re-running this script.
River network: HydroRIVERS v1.0, North America (Lehner & Grill 2013; the network used by Ehalt Macedo et al. 2022).
               Each reach has an ID, the ID of the next reach downstream (NEXT_DOWN, 0 = ocean or inland sink) and a length.
Snapping     : each plant is attached to the nearest river vertex within SNAP_MAX_KM (plant coordinates from the CWNS;
               the outfall location is not available for all plants).
Tracing      : from the snapped point, follow NEXT_DOWN until MAX_KM river kilometres, until the river ends, or until it
               leaves U.S. land: a reach with no vertex inside a U.S. state polygon lies in the Great Lakes, the ocean,
               an estuary or another country, where dilution is very large (as in Ehalt Macedo et al. 2022, who treated
               discharges to the ocean or large lakes as infinitely diluted). Tracing stops there.
               For every reach we store the river distance from the nearest high plant to the start and to the end of the
               reach, so any downstream distance (10, 50, 100, 200 km) can be selected later.

Input : 01_Data/02_Processed/PFAS-WWTP_D01_Processed_NationalPredictions_v02.xlsx (sheet Predictions)
        01_Data/01_Raw/PFAS-WWTP_D02_CWNS2022/2022CWNS_NATIONAL_Sept2026/DISCHARGES.csv
        01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS/.../HydroRIVERS_v10_na.shp and .dbf  (download: https://www.hydrosheds.org/products/hydrorivers,
        file "HydroRIVERS_v10_na_shp.zip"; unzip anywhere inside 01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS)
        01_Data/03_Reference/us_states_boundaries.geojson (U.S. land; the Great Lakes are not part of the state polygons)
Output: 01_Data/02_Processed/PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx
        sheets README, Summary, Start_plants, Reaches_Load_PFAS10
Only numpy, pandas and scipy are needed (the shapefile is read directly).
"""
import glob
import os
import struct

import json

import numpy as np
import pandas as pd
from matplotlib.path import Path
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
PRED_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_NationalPredictions_v02.xlsx")
DISCHARGES_CSV = os.path.join(RAW, "PFAS-WWTP_D02_CWNS2022", "2022CWNS_NATIONAL_Sept2026", "DISCHARGES.csv")
HYDRORIVERS_SHP = glob.glob(os.path.join(RAW, "PFAS-WWTP_D09_HydroRIVERS", "**", "HydroRIVERS_v10_na.shp"), recursive=True)
STATES_GEOJSON = os.path.join(REF, "us_states_boundaries.geojson")
OUT_XLSX = os.path.join(PROC, "PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx")
MODELS = {"Load_PFAS10": "ΣPFAS load (> 0.25 g/day)"}   # only the ΣPFAS load model is used
P_MIN = 0.5                      # start plants: predicted probability of high load >= 0.5
P_TIER = 0.75                    # higher-confidence tier (subset, reported separately)
MAX_KM = 200.0                   # trace this many river kilometres downstream
SNAP_MAX_KM = 5.0                # plants farther than this from any HydroRIVERS reach are not traced
REPORT_KM = [10, 50, 100, 200]   # downstream distances reported in the summary
BBOX = (-130.0, 20.0, -60.0, 55.0)  # lon/lat window read from the North America file (contiguous U.S. + margins)
if not HYDRORIVERS_SHP:
    raise FileNotFoundError("HydroRIVERS_v10_na.shp not found under '01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS'. Download "
                            "HydroRIVERS_v10_na_shp.zip from https://www.hydrosheds.org/products/hydrorivers and unzip it there.")
SHP = HYDRORIVERS_SHP[0]


def km_xy(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area projection in kilometres (as the maps); distance error < 2% across the contiguous U.S."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    return 6371.0 * np.column_stack([rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))])


# ---------------------------------------------------------------- 1. read HydroRIVERS attributes (.dbf)
with open(SHP[:-4] + ".dbf", "rb") as f:
    head = f.read(32)
    n_rec, head_len, rec_len = struct.unpack("<IHH", head[4:12])
    fields, pos = [], 1                                          # first byte of a record is the deletion flag
    while True:
        d = f.read(32)
        if d[0] == 0x0D:
            break
        name = d[:11].split(b"\x00")[0].decode()
        fields.append((name, pos, d[16]))
        pos += d[16]
    f.seek(head_len)
    raw = np.frombuffer(f.read(n_rec * rec_len), dtype=f"S{rec_len}")
raw = raw.view(np.uint8).reshape(n_rec, rec_len)
attr = {}
for name, start, width in fields:
    if name in ("HYRIV_ID", "NEXT_DOWN", "LENGTH_KM", "DIS_AV_CMS", "ORD_STRA", "ENDORHEIC"):
        col = raw[:, start:start + width].copy().view(f"S{width}").ravel()
        attr[name] = pd.to_numeric(pd.Series(col).str.decode("ascii").str.strip(), errors="coerce").values
rivers = pd.DataFrame(attr)
print("HydroRIVERS reaches in file:", len(rivers))

# ---------------------------------------------------------------- 2. read reach geometry (.shp polylines) inside BBOX
with open(SHP, "rb") as f:
    buf = f.read()
offset, rec = 100, 0
keep_idx, vx, vy, vreach, vcum = [], [], [], [], []
while offset < len(buf):
    content_len = struct.unpack_from(">i", buf, offset + 4)[0] * 2
    c = offset + 8
    shape_type = struct.unpack_from("<i", buf, c)[0]
    if shape_type == 3:
        xmin, ymin, xmax, ymax = struct.unpack_from("<4d", buf, c + 4)
        if xmax >= BBOX[0] and xmin <= BBOX[2] and ymax >= BBOX[1] and ymin <= BBOX[3]:
            n_parts, n_pts = struct.unpack_from("<2i", buf, c + 36)
            pts = np.frombuffer(buf, dtype="<f8", count=n_pts * 2, offset=c + 44 + 4 * n_parts).reshape(-1, 2)
            xy = km_xy(pts[:, 0], pts[:, 1])
            cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
            keep_idx.append(rec)
            vx.append(pts[:, 0]); vy.append(pts[:, 1]); vreach.append(np.full(n_pts, rec)); vcum.append(cum / max(cum[-1], 1e-9))
    offset += 8 + content_len
    rec += 1
vx, vy, vreach, vcum = map(np.concatenate, (vx, vy, vreach, vcum))      # vcum = fraction of the reach length travelled
print("reaches inside the U.S. window:", len(keep_idx), "| vertices:", len(vx))

hyriv_id = rivers.HYRIV_ID.values.astype(np.int64)
next_down = dict(zip(hyriv_id, rivers.NEXT_DOWN.values.astype(np.int64)))
length_km = dict(zip(hyriv_id, rivers.LENGTH_KM.values))
tree = cKDTree(km_xy(vx, vy))
rec_of = {r: i for i, r in enumerate(hyriv_id)}                      # HYRIV_ID -> record number
v_first = np.searchsorted(vreach, np.arange(len(hyriv_id)), "left")  # vertex range of each record
v_last = np.searchsorted(vreach, np.arange(len(hyriv_id)), "right")

state_paths = []
for feat in json.load(open(STATES_GEOJSON, encoding="utf-8"))["features"]:
    g = feat["geometry"]
    for part in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
        ring = np.asarray(part[0])
        state_paths.append((Path(ring), ring[:, 0].min(), ring[:, 0].max(), ring[:, 1].min(), ring[:, 1].max()))
land_cache = {}


def on_us_land(rid):
    """True if at least one vertex of the reach lies inside a U.S. state polygon."""
    if rid not in land_cache:
        r = rec_of[rid]
        pts = np.column_stack([vx[v_first[r]:v_last[r]], vy[v_first[r]:v_last[r]]])
        inside = False
        for path, x0, x1, y0, y1 in state_paths:
            m = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
            if m.any() and path.contains_points(pts[m]).any():
                inside = True
                break
        land_cache[rid] = inside
    return land_cache[rid]

# ---------------------------------------------------------------- 3. start plants
pred = pd.read_excel(PRED_XLSX, sheet_name="Predictions")
pred["CWNS_ID"] = pred.CWNS_ID.astype(str).str.zfill(11)
dis = pd.read_csv(DISCHARGES_CSV, dtype={"CWNS_ID": str})
dis["CWNS_ID"] = dis.CWNS_ID.str.zfill(11)
types = dis.groupby("CWNS_ID").DISCHARGE_TYPE.apply(lambda s: "; ".join(sorted(set(s))))
surface = set(dis.loc[dis.DISCHARGE_TYPE == "Outfall To Surface Waters", "CWNS_ID"])
pred["Discharge_types_CWNS"] = pred.CWNS_ID.map(types).fillna("Not reported")
pred["Outfall_to_surface_water"] = pred.CWNS_ID.isin(surface)

dist_km, vert = tree.query(km_xy(pred.Longitude, pred.Latitude))
pred["Snap_distance_km"] = dist_km.round(3)
pred["Snapped_HYRIV_ID"] = hyriv_id[vreach[vert]]
pred["Snap_fraction_along_reach"] = vcum[vert]
pred.loc[pred.Snap_distance_km > SNAP_MAX_KM, "Snapped_HYRIV_ID"] = -1

# ---------------------------------------------------------------- 4. trace downstream for each model
# For every reach and probability tier the distance along the reach is described by (i) the river distance at its upstream
# end from plants further upstream (Dist_top_km) and (ii) the positions (fraction of the reach length, 0 = upstream end) of the
# plants that discharge into the reach. A point at fraction f of the reach is f*L km below the upstream end, or (f - a)*L km
# below the nearest plant upstream of it on the same reach (a <= f); points above the outfall of the plant (f < a) that are not
# downstream of another plant are not affected. (Earlier version: the whole reach was assigned distances from its upstream end.)
reach_tables, plant_rows, summary = {}, [], []
TIER_P = {"P050": P_MIN, "P075": P_TIER}
for m, label in MODELS.items():
    p = pred[f"P_high_{m}"]
    start = pred[(p >= P_MIN) & pred.Outfall_to_surface_water & (pred.Snapped_HYRIV_ID > 0)]
    n_start_off_land = 0
    best = {}                     # HYRIV_ID -> dict(top, snaps, n, maxp) per tier
    for _, r in start.iterrows():
        pr = r[f"P_high_{m}"]
        cur = int(r.Snapped_HYRIV_ID)
        a = float(r.Snap_fraction_along_reach)
        if not on_us_land(cur):   # plant snapped to a Great Lakes / coastal reach: discharge to a large water body
            n_start_off_land += 1
            continue
        tiers = [t for t, pmin in TIER_P.items() if pr >= pmin]
        d_top = 0.0
        first = True
        d1 = length_km[cur] * (1 - a)                              # distance at the downstream end of the first reach
        while True:
            b = best.setdefault(cur, {t: {"top": np.inf, "snaps": []} for t in TIER_P} | {"n": 0, "maxp": 0.0})
            for t in tiers:
                if first:
                    b[t]["snaps"].append(a)
                else:
                    b[t]["top"] = min(b[t]["top"], d_top)
            b["n"], b["maxp"] = b["n"] + 1, max(b["maxp"], pr)
            nxt = next_down.get(cur, 0)
            if d1 >= MAX_KM or nxt == 0 or nxt not in length_km or not on_us_land(nxt):
                break
            cur, d_top, d1, first = nxt, d1, d1 + length_km[nxt], False
    rows = []
    for k, b in best.items():
        L = length_km[k]
        row = {"HYRIV_ID": k, "Max_P_upstream": b["maxp"], "N_plants_upstream": b["n"], "LENGTH_KM": L}
        for t, suf in (("P050", ""), ("P075", "_P075")):
            sn = sorted(b[t]["snaps"])
            top = b[t]["top"]
            ends = ([top + L] if np.isfinite(top) else []) + [(1 - a_) * L for a_ in sn]
            starts = ([top] if np.isfinite(top) else []) + [0.0] * len(sn)
            row[f"Dist_start_km{suf}"] = min(starts) if starts else np.nan     # smallest distance on the reach
            row[f"Dist_end_km{suf}"] = min(ends) if ends else np.nan           # distance at the downstream end
            row[f"Dist_top_km{suf}"] = top if np.isfinite(top) else np.nan     # distance at the upstream end (plants upstream)
            row[f"Snap_fracs{suf}"] = ";".join(f"{a_:.5f}" for a_ in sn)       # outfall positions on the reach
        rows.append(row)
    t = pd.DataFrame(rows).merge(rivers[["HYRIV_ID", "DIS_AV_CMS", "ORD_STRA"]], on="HYRIV_ID", how="left")
    t["Tier"] = np.where(t.Max_P_upstream >= P_TIER, f"P >= {P_TIER}", f"{P_MIN} <= P < {P_TIER}")
    t = t[["HYRIV_ID", "Dist_start_km", "Dist_end_km", "Max_P_upstream", "N_plants_upstream", "Dist_start_km_P075",
           "LENGTH_KM", "DIS_AV_CMS", "ORD_STRA", "Tier", "Dist_top_km", "Snap_fracs", "Dist_end_km_P075",
           "Dist_top_km_P075", "Snap_fracs_P075"]]
    t = t.sort_values("Dist_start_km").round(4)
    reach_tables[m] = t

    sel = pred[(p >= P_MIN)]
    for tier, mask in ((f"P >= {P_MIN}", p >= P_MIN), (f"P >= {P_TIER}", p >= P_TIER)):
        row = {"Model": label, "Plants": tier, "High plants": int(mask.sum()),
               "With outfall to surface water": int((mask & pred.Outfall_to_surface_water).sum()),
               "Traced (snapped within %g km)" % SNAP_MAX_KM:
                   int((mask & pred.Outfall_to_surface_water & (pred.Snapped_HYRIV_ID > 0)).sum())}
        suf = "" if tier == f"P >= {P_MIN}" else "_P075"
        dcol, ecol = f"Dist_start_km{suf}", f"Dist_end_km{suf}"
        for km in REPORT_KM:      # reaches whose start lies within km of a high plant; river km counted up to km
            r_ = t[t[dcol] < km]
            row[f"Reaches within {km} km"] = len(r_)
            row[f"River km within {km} km"] = round(float((np.minimum(r_[ecol], km) - r_[dcol]).clip(lower=0).sum()), 1)
        summary.append(row)
    plant_rows.append(sel.assign(Model=label)[["Model", "CWNS_ID", "Facility_name_CWNS", "State", "Latitude", "Longitude",
                                                f"P_high_{m}", "Discharge_types_CWNS", "Outfall_to_surface_water",
                                                "Snap_distance_km", "Snapped_HYRIV_ID"]]
                      .rename(columns={f"P_high_{m}": "P_high"}))
    print(label, "| plants:", len(start), "| snapped to a Great Lakes / coastal reach (not traced):", n_start_off_land,
          "| reaches:", len(t))

# ---------------------------------------------------------------- 5. write
readme = pd.DataFrame({"Item": ["Script", "Purpose", "Start plants", "River network", "Snapping", "Tracing",
                                "Reaches sheets", "Use in step 5"],
                       "Description": [
                           "PFAS-WWTP_D09_04_DownstreamReaches.py",
                           "River reaches downstream of WWTPs predicted to have high PFAS loads.",
                           f"P(high ΣPFAS load) >= {P_MIN} and an 'Outfall To Surface Waters' discharge in the 2022 CWNS.",
                           "HydroRIVERS v1.0 North America (reaches draining > 10 km2 or with mean flow > 0.1 m3/s).",
                           f"Plant coordinates (CWNS) attached to the nearest river vertex within {SNAP_MAX_KM} km.",
                           f"Follow NEXT_DOWN for up to {MAX_KM:g} river km, until the ocean / an inland sink, or until "
                           "the river leaves U.S. land (Great Lakes, ocean, estuary, other country).",
                           "One row per reach: smallest (Dist_start_km) and downstream-end (Dist_end_km) river distance (km) "
                           "from the nearest high plant; Dist_top_km = distance at the upstream end of the reach from plants "
                           "further upstream; Snap_fracs = positions (0 = upstream end, 1 = downstream end) of the outfalls on "
                           "the reach (parts of a reach above the outfall are not downstream of it). The same columns with "
                           "suffix _P075 for plants with P >= 0.75 (empty if none). Highest probability and number of high "
                           "plants upstream.",
                           "Select reaches with Dist_start_km < D (or Dist_start_km_P075 < D for the 0.75 tier); the distance "
                           "of a point at fraction f of a reach is Dist_top_km + f*LENGTH_KM or (f - a)*LENGTH_KM for the "
                           "nearest outfall a <= f (see the helper in steps 05-13)."]})
with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    pd.DataFrame(summary).to_excel(w, sheet_name="Summary", index=False)
    pd.concat(plant_rows).to_excel(w, sheet_name="Start_plants", index=False)
    for m, t in reach_tables.items():
        t.to_excel(w, sheet_name=f"Reaches_{m}", index=False)
print("written", OUT_XLSX)
