"""PFAS-WWTP_D03-D04_FigS12_SourceFacilitiesInSewersheds.py -- Supplementary Fig. 12: potential PFAS source facilities within the service areas (sewersheds) of the 15,459 plants.

A facility is kept if it lies inside the sewershed polygon of at least one of the 15,459 plants (point in polygon,
holes respected). Each point is one facility, coloured by industry category.
Input : 01_Data/01_Raw/PFAS-WWTP_D04_CorporateFacilities/PFAS-WWTP_D04_PFASAnalyticTools_Facilities.xlsx (EPA PFAS Analytic Tools);
        01_Data/01_Raw/PFAS-WWTP_D03_SewerNetwork/Current Release/V_1_1.gpkg (EPA sewersheds); 01_Data/02_Processed/PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx;
        01_Data/03_Reference/us_states_boundaries.geojson
Output: 04_Figures/PFAS-WWTP_FigS12_D03-D04_SourceFacilitiesInSewersheds_v01.png, .pdf
"""
import json
import os
import sqlite3
import struct

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.path import Path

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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_FigS12_D03-D04_SourceFacilitiesInSewersheds_v01")             # + .png / .pdf
FAC_XLSX = os.path.join(RAW, "PFAS-WWTP_D04_CorporateFacilities", "PFAS-WWTP_D04_PFASAnalyticTools_Facilities.xlsx")
STATES_GEOJSON = os.path.join(REF, "us_states_boundaries.geojson")
GPKG = os.path.join(RAW, "PFAS-WWTP_D03_SewerNetwork", "Current Release", "V_1_1.gpkg")
NAT_XLSX = os.path.join(PROC, "PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx")
FONT = 9
NOT_CONUS = {"AK", "HI", "PR", "GU", "VI", "MP", "AS", "Other"}
CATEGORIES = {  # industry in the source file -> name used in the paper (as in Supplementary Fig. 13)
    "Airports": "Airports", "Cement Mfg": "Cement manufacturing", "Airports (Part 139)": "Certificated commercial airports",
    "Chemical Mfg": "Chemical manufacturing", "Cleaning Product Mfg": "Cleaning product manufacturing",
    "Consumer Products": "Consumer products", "Electronics Industry": "Electronics", "Fire Protection": "Fire protection",
    "Fire Training": "Fire training", "Furniture and Carpet": "Furniture and carpet", "Glass Products": "Glass products",
    "Industrial Gas": "Industrial gas", "Metal Coating": "Metal coating", "Metal Machinery Mfg": "Metal machinery manufacturing",
    "Mining and Refining": "Mining and refining", "National Defense": "National defense", "Oil and Gas": "Oil and gas",
    "Paints and Coatings": "Paints and coatings", "Paper Mills and Products": "Paper mills and products",
    "Petroleum": "Petroleum", "Plastics and Resins": "Plastics and resins", "Printing": "Printing",
    "Textiles and Leather": "Textiles and leather", "Waste Management": "Waste management"}
COLOURS = None                                                  # hls palette in category order
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": FONT, "pdf.fonttype": 42})


def albers(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area conic projection (degrees -> x, y)."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    return rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))


def gpkg_polygons(blob):
    """GeoPackage (multi)polygon blob -> list of polygons, each a list of rings (first ring = outer boundary)."""
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 0x07]
    wkb = blob[8 + env:]
    e = "<" if wkb[0] == 1 else ">"
    kind = struct.unpack_from(e + "I", wkb, 1)[0] & 0xFF
    pos, out = 5, []

    def polygon(pos):
        n_rings = struct.unpack_from(e + "I", wkb, pos)[0]
        pos += 4
        rings = []
        for _ in range(n_rings):
            n = struct.unpack_from(e + "I", wkb, pos)[0]
            rings.append(np.array(struct.unpack_from(e + f"{2 * n}d", wkb, pos + 4)).reshape(-1, 2))
            pos += 4 + 16 * n
        return rings, pos
    if kind == 6:
        n = struct.unpack_from(e + "I", wkb, pos)[0]
        pos += 4
        for _ in range(n):
            r, pos = polygon(pos + 5)
            out.append(r)
    elif kind == 3:
        out.append(polygon(pos)[0])
    return out


polys = []
for f in json.load(open(STATES_GEOJSON, encoding="utf-8"))["features"]:
    if f["properties"]["name"] in ("Alaska", "Hawaii", "Puerto Rico"):
        continue
    g = f["geometry"]
    for part in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
        ring = np.asarray(part[0])
        polys.append(np.column_stack(albers(ring[:, 0], ring[:, 1])))

# ---------------------------------------------------------------- facilities in the contiguous U.S.
fac = pd.read_excel(FAC_XLSX, usecols=["Facility", "State", "Industry", "Latitude", "Longitude"])
fac["State"] = fac.State.astype(str).str.strip()
fac["Latitude"] = pd.to_numeric(fac.Latitude, errors="coerce")
fac["Longitude"] = pd.to_numeric(fac.Longitude, errors="coerce")
fac = fac[fac.Industry.isin(list(CATEGORIES)) & ~fac.State.isin(NOT_CONUS) & fac.Latitude.between(24, 50)
          & fac.Longitude.between(-125, -66)].copy()
fac["Category"] = fac.Industry.map(CATEGORIES)
import colorsys
names = list(CATEGORIES.values())                                # legend order
colour = {k: colorsys.hls_to_rgb(0.01 + 0.78 * i / (len(names) - 1), 0.55, 0.6) for i, k in enumerate(names)}
# ---------------------------------------------------------------- keep facilities inside the sewersheds of the 15,459 plants
nat = pd.read_excel(NAT_XLSX, sheet_name="Predictors_all_plants", usecols=["CWNS_ID", "Design_flow_CWNS_MGD", "Population_served_2020"])
# data screening as in step 03: plants with a missing CWNS design flow, or a design flow below 20 gallons per person served per day, are not analysed
nat = nat[~(nat.Design_flow_CWNS_MGD.isna() | ((nat.Population_served_2020 > 0) & (nat.Design_flow_CWNS_MGD * 1e6 / nat.Population_served_2020 < 20)))].reset_index(drop=True)
plants = set(nat.CWNS_ID.astype(str).str.zfill(11))
con = sqlite3.connect(GPKG)
fids = {fid for fid, cid in con.execute("SELECT fid, CWNS_ID FROM Sewersheds") if str(cid).zfill(11) in plants}
lon, lat = fac.Longitude.values, fac.Latitude.values
candidates = {}                                                  # sewershed fid -> facility rows whose point is in its bbox
for i, (x, y) in enumerate(zip(lon, lat)):
    for (fid,) in con.execute("SELECT id FROM rtree_Sewersheds_geom WHERE minx<=? AND maxx>=? AND miny<=? AND maxy>=?",
                              (x, x, y, y)):
        if fid in fids:
            candidates.setdefault(fid, []).append(i)
inside = np.zeros(len(fac), bool)
pts = np.column_stack([lon, lat])
for fid, rows in candidates.items():
    rows = np.array(rows)
    rows = rows[~inside[rows]]
    if not len(rows):
        continue
    for rings in gpkg_polygons(con.execute("SELECT geom FROM Sewersheds WHERE fid=?", (fid,)).fetchone()[0]):
        hit = Path(rings[0]).contains_points(pts[rows])
        for hole in rings[1:]:
            hit &= ~Path(hole).contains_points(pts[rows])
        inside[rows[hit]] = True
fac = fac[inside]
print(f"{len(fac):,} facilities inside the sewersheds of {len(fids):,} sewershed polygons")
fac = fac.sample(frac=1, random_state=42)                     # random drawing order: no category hides another
fac["x"], fac["y"] = albers(fac.Longitude, fac.Latitude)

fig, ax = plt.subplots(figsize=(183 / 25.4, 5.0))
fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.18)
ax.add_collection(PolyCollection(polys, facecolor="#efefea", edgecolor="#9a9a9a", linewidth=0.3))
ax.scatter(fac.x, fac.y, s=0.6, c=fac.Category.map(colour).tolist(), linewidths=0, rasterized=True)
ax.set_aspect("equal")
ax.set_anchor("S")
ax.autoscale_view()
ax.axis("off")
counts = fac.Category.value_counts()
handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=4, color=colour[k], label=k)
           for k in names]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=FONT - 2.5, handletextpad=0.1,
           columnspacing=0.8, labelspacing=0.3)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf", dpi=600)
print("written FigS12", len(fac), "facilities")
