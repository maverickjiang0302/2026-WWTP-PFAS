"""PFAS-WWTP_D09-D15_Fig02_DownstreamExposure.py -- Fig. 2: rivers downstream of WWTPs predicted to have high ΣPFAS loads and the people, drinking water
water systems, private wells and cropland along them (contiguous U.S.). Datasets D09-D12 and D15 (private wells).

a  Map: river reaches within 50 river km downstream of plants with P(high ΣPFAS load) >= 0.5, coloured by river distance
   from the nearest such plant; dots = traced plants (dark: P >= 0.75; light: 0.5 <= P < 0.75).
b  Surface area of the affected rivers as a function of the downstream distance considered, for P >= 0.5 and P >= 0.75:
   sum over reaches of length x channel width, width estimated from the HydroRIVERS mean discharge Q (m3/s) with the
   hydraulic-geometry relation w = 7.2 Q^0.5 m (Moody & Troutman 2002). Lakes and reservoirs are not included.
c-f  P >= 0.5; g-j  P >= 0.75: population (millions), surface-water community drinking water systems (number), private
   domestic wells (10^3 households on private wells) and cropland (10^3 km2) within buffer width W of the affected rivers,
   over downstream distance D = 0-50 river km (1 km steps) and W = 0.25-5 km (0.25 km steps); contour lines as in CONTOURS.
   Each variable has the same colour scale in both tiers.
The composition of the baseline scenario by group is in Supplementary Fig. 15, and its
   sensitivity to the downstream scenario in Fig. 3.
Input : 01_Data/02_Processed/PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx (step 04); 01_Data/01_Raw/PFAS-WWTP_D09_HydroRIVERS/.../HydroRIVERS_v10_na.shp and .dbf;
        01_Data/03_Reference/us_states_boundaries.geojson; 01_Data/02_Processed/PFAS-WWTP_D10_Processed_PopulationDownstream_v03.xlsx, ..._D11_Processed_DrinkingWaterDownstream_v02.xlsx,
        ..._D12_Processed_CroplandDownstream_v02.xlsx (steps 05-07), ..._D15_Processed_PrivateWellsDownstream_v02.xlsx (step 06b);
        01_Data/02_Processed/PFAS-WWTP_D09-D12_Processed_BaselineD20W1_v03.xlsx (step 09)
Output: 04_Figures/PFAS-WWTP_Fig02_D09-D15_DownstreamExposure_v09.png, .pdf; 01_Data/02_Processed/PFAS-WWTP_D09-D15_Processed_Fig02_SourceData_v09.xlsx
"""
import glob
import json
import os
import struct

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MaxNLocator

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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_Fig02_D09-D15_DownstreamExposure_v09")             # + .png / .pdf
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D09-D15_Processed_Fig02_SourceData_v09.xlsx")
REACH_XLSX = os.path.join(PROC, "PFAS-WWTP_D09_Processed_DownstreamReaches_v03.xlsx")
SHP = glob.glob(os.path.join(RAW, "PFAS-WWTP_D09_HydroRIVERS", "**", "HydroRIVERS_v10_na.shp"), recursive=True)[0]
STATES_GEOJSON = os.path.join(REF, "us_states_boundaries.geojson")
FONT, LETTER = 9, 12
MAX_KM = 50
DIST_BINS = [0, 10, 20, 30, 40, 50]
TIERS = [("P050", "P ≥ 0.5"), ("P075", "P ≥ 0.75")]
VARS = [  # file, sheet prefix, scale, colour bar label, colour map
    ("PFAS-WWTP_D10_Processed_PopulationDownstream_v03.xlsx", "Population", 1e-6, "Population\n(millions)", "Blues"),
    ("PFAS-WWTP_D11_Processed_DrinkingWaterDownstream_v03.xlsx", "Systems", 1, "Community water systems\n(number)", "Purples"),
    ("PFAS-WWTP_D15_Processed_PrivateWellsDownstream_v03.xlsx", "Wells", 1e-3, "Private wells\n(10$^3$ households)", "Oranges"),
    ("PFAS-WWTP_D12_Processed_CroplandDownstream_v03.xlsx", "Cropland", 1e-3, "Cropland\n(10$^3$ km$^2$)", "Greens"),
]
H_IN = 5.67                                          # figure height (inches); positions below are given in inches
SHIFT = 3.5                                          # panel positions below are given in inches from a reference baseline
AB_UP = 0.22                                         # a and b raised above c-j (inches)


def fy(inches):
    """Height (inches) as a figure fraction."""
    return inches / H_IN


def fp(inches):
    """Vertical position (inches from the reference baseline) as a figure fraction."""
    return (inches - SHIFT) / H_IN


plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": FONT, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})


def albers(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area conic projection (degrees -> x, y), as in Supplementary Fig. 1."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    return rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))


# ---------------------------------------------------------------- data: rivers and plants
reach = pd.read_excel(REACH_XLSX, sheet_name="Reaches_Load_PFAS10")
plants = pd.read_excel(REACH_XLSX, sheet_name="Start_plants")
plants = plants[plants.Outfall_to_surface_water & (plants.Snapped_HYRIV_ID > 0)]
near = reach[reach.Dist_start_km < MAX_KM]                 # reaches drawn: within MAX_KM downstream
dist = dict(zip(near.HYRIV_ID, near.Dist_start_km))
order = dict(zip(reach.HYRIV_ID, reach.ORD_STRA))

with open(SHP[:-4] + ".dbf", "rb") as f:
    head = f.read(32)
    n_rec, head_len, rec_len = struct.unpack("<IHH", head[4:12])
    width = f.read(32)[16]
    f.seek(head_len)
    raw = np.frombuffer(f.read(n_rec * rec_len), dtype=f"S{rec_len}")
rec_id = np.array([int(r[1:1 + width]) for r in raw])

segs, seg_dist, seg_width = [], [], []
with open(SHP, "rb") as f:
    buf = f.read()
offset, rec = 100, 0
while offset < len(buf):
    content_len = struct.unpack_from(">i", buf, offset + 4)[0] * 2
    rid = rec_id[rec]
    if rid in dist:
        c = offset + 8
        n_parts, n_pts = struct.unpack_from("<2i", buf, c + 36)
        pts = np.frombuffer(buf, dtype="<f8", count=n_pts * 2, offset=c + 44 + 4 * n_parts).reshape(-1, 2)
        segs.append(np.column_stack(albers(pts[:, 0], pts[:, 1])))
        seg_dist.append(dist[rid])
        seg_width.append(0.2 + 0.1 * max(order[rid] - 3, 0))
    offset += 8 + content_len
    rec += 1
seg_dist = np.array(seg_dist)
draw = np.argsort(-seg_dist)

polys = []
for feat in json.load(open(STATES_GEOJSON, encoding="utf-8"))["features"]:
    if feat["properties"]["name"] in ("Alaska", "Hawaii", "Puerto Rico"):
        continue
    g = feat["geometry"]
    for part in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
        ring = np.asarray(part[0])
        polys.append(np.column_stack(albers(ring[:, 0], ring[:, 1])))
allxy = np.vstack(polys)
PAD = 0.01 * (allxy[:, 0].max() - allxy[:, 0].min())
XLIM = (allxy[:, 0].min() - PAD, allxy[:, 0].max() + PAD)
YLIM = (allxy[:, 1].min() - PAD, allxy[:, 1].max() + PAD)
plants["x"], plants["y"] = albers(plants.Longitude, plants.Latitude)


reach["Width_km"] = 7.2 * reach.DIS_AV_CMS.clip(lower=0) ** 0.5 / 1000   # channel width (Moody & Troutman 2002)


def _snaps(v):
    return sorted(float(x) for x in str(v).split(";")) if pd.notna(v) and str(v) != "" else []


_REACH_TIERS = {}
for _dcol, _suf in (("Dist_start_km", ""), ("Dist_start_km_P075", "_P075")):
    _r = reach[reach[_dcol].notna()]
    _REACH_TIERS[_dcol] = (_r.LENGTH_KM.values, _r[f"Dist_top_km{_suf}"].values,
                           [_snaps(v) for v in _r[f"Snap_fracs{_suf}"]], _r.Width_km.values)


def river_area(dcol, km):
    """Surface area (km2) of the river up to km river km downstream of the nearest WWTP of the tier: length x width, where
    the length of a reach is the part within km of the nearest outfall upstream (the part of a reach above the outfall and
    the reaches of plants of the other tier are not counted)."""
    L, top, snaps, width = _REACH_TIERS[dcol]
    tot = 0.0
    for l, t, sn, w in zip(L, top, snaps, width):
        edges = sn + [1.0]
        f = min(edges[0], max(0.0, (km - t) / l)) if np.isfinite(t) else 0.0   # above the first outfall, from upstream
        for i, a in enumerate(sn):                                              # below each outfall
            f += min(edges[i + 1], a + km / l) - a
        tot += f * l * w
    return float(tot)


curve_km = np.arange(0, MAX_KM + 1, 1)
curve = pd.DataFrame({"Downstream distance (km)": curve_km,
                      "River surface area, P >= 0.5 (km2)": [river_area("Dist_start_km", k) for k in curve_km],
                      "River surface area, P >= 0.75 (km2)": [river_area("Dist_start_km_P075", k) for k in curve_km]})

# ---------------------------------------------------------------- data: D x W grids
grids = {}
for fname, sheet, scale, *_ in VARS:
    for t, _ in TIERS:
        grids[(sheet, t)] = pd.read_excel(os.path.join(PROC, fname), sheet_name=f"{sheet}_{t}", index_col=0) * scale
g0 = grids[(VARS[0][1], "P050")]
D = g0.index.values.astype(float)
W = np.array([float(c.split("=")[1].replace("km", "")) for c in g0.columns])
dD, dW = D[1] - D[0], W[1] - W[0]
D_edges = np.concatenate([D - dD / 2, [D[-1] + dD / 2]])
W_edges = np.concatenate([W - dW / 2, [W[-1] + dW / 2]])



CONTOURS = {  # contour lines per variable and tier
    ("Population", "P050"): [10, 50, 100], ("Population", "P075"): [10, 50, 100],
    ("Systems", "P050"): [2500, 3500, 4500], ("Systems", "P075"): [1500, 2500, 3000],
    ("Wells", "P050"): [500, 1500, 3000], ("Wells", "P075"): [250, 1000, 2000],
    ("Cropland", "P050"): [10, 40, 75], ("Cropland", "P075"): [2, 15, 40]}


def contour_levels(lo, hi, n=3):
    """n consecutive multiples of a round step (1, 2, 2.5 or 5 x 10^k), as widely spaced as fits inside the range, centred."""
    r = hi - lo
    best = None
    for k in range(-2, 8):
        for m in (1, 2, 2.5, 5):
            step = m * 10 ** k
            mid = np.round((lo + hi) / 2 / step) * step
            lv = mid + step * (np.arange(n) - (n - 1) / 2)
            if lv[0] > lo + 0.08 * r and lv[-1] < hi - 0.08 * r and (best is None or step > best[0]):
                best = (step, lv)
    return list(best[1])


def label_points(cs):
    """One label position per contour line: the middle of the visible line."""
    pts = []
    for path in cs.get_paths():
        v = path.vertices
        if len(v):
            cum = np.concatenate([[0], np.cumsum(np.hypot(*(np.diff(v, axis=0) / [MAX_KM, 5]).T))])
            pts.append(tuple(v[np.argmin(abs(cum - cum[-1] / 2))]))
    return pts


# ---------------------------------------------------------------- figure (183 mm wide)
fig = plt.figure(figsize=(183 / 25.4, H_IN))

# a: map
ax = fig.add_axes([0.0, fp(6.62 + AB_UP), 0.64, fy(2.3)])
cmap_d = ListedColormap(plt.get_cmap("YlGnBu_r")(np.linspace(0.05, 0.8, len(DIST_BINS) - 1)))
norm_d = BoundaryNorm(DIST_BINS, cmap_d.N)
ax.add_collection(PolyCollection(polys, facecolor="#efefea", edgecolor="#9a9a9a", linewidth=0.3, zorder=0))
lc = LineCollection([segs[i] for i in draw], array=seg_dist[draw], cmap=cmap_d, norm=norm_d,
                    linewidths=np.array(seg_width)[draw], capstyle="round", zorder=1)
ax.add_collection(lc)
low, high = plants[plants.P_high < 0.75], plants[plants.P_high >= 0.75]
ax.scatter(low.x, low.y, s=0.8, c="#f4a582", linewidths=0, zorder=2)
ax.scatter(high.x, high.y, s=0.8, c="#b2182b", linewidths=0, zorder=3)
ax.set_xlim(XLIM)
ax.set_ylim(YLIM)
ax.set_aspect("equal")
ax.axis("off")
fig.text(0.01, 0.99, "a", fontsize=LETTER, fontweight="bold", va="top")
cax = fig.add_axes([0.075, fp(7.02 + AB_UP), 0.15, fy(0.07)])
cb = fig.colorbar(lc, cax=cax, orientation="horizontal", ticks=DIST_BINS)
cb.set_label("River distance downstream (km)", fontsize=FONT - 1)
cb.ax.tick_params(labelsize=FONT - 1, length=2, width=0.4)
cb.outline.set_linewidth(0.4)
handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=3.5, markeredgewidth=0, color="#b2182b", label="P ≥ 0.75"),
           plt.Line2D([], [], marker="o", linestyle="", markersize=3.5, markeredgewidth=0, color="#f4a582",
                      label="0.5 ≤ P < 0.75")]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.50, fp(6.65 + AB_UP)), ncol=1, frameon=False, fontsize=FONT - 1,
           handletextpad=0.1, labelspacing=0.25)

# b: river surface area
bx = fig.add_axes([0.775, fp(7.12 + AB_UP), 0.205, fy(1.72)])
bx.plot(curve_km, curve.iloc[:, 1] / 1000, color="#225ea8", linewidth=1.2, label="High-risk")
bx.plot(curve_km, curve.iloc[:, 2] / 1000, color="#b2182b", linewidth=1.2, label="Extreme-risk")
bx.set_xlim(0, MAX_KM)
bx.set_ylim(0, 6)                                                  # room for the legend; axis ends at a tick
bx.set_yticks(range(0, 7, 2))
bx.set_xticks(DIST_BINS)
bx.set_xlabel("Downstream distance (km)")
bx.set_ylabel("River surface area (10$^3$ km$^2$)")
bx.spines[["top", "right"]].set_visible(False)
bx.tick_params(direction="out")
bx.legend(frameon=False, loc="upper left", handlelength=1.0, handletextpad=0.4, borderaxespad=0.2, fontsize=FONT - 1)
fig.text(0.655, 0.99, "b", fontsize=LETTER, fontweight="bold", va="top")

# c-j: heatmaps (rows = tiers: P >= 0.5, P >= 0.75; columns = variables), square, colour bar at the right of each
SIDE = 1.08                                           # heatmap side (inches)
COL_X = [0.07, 0.31, 0.55, 0.79]                      # left edge of each column (figure fraction)
ROW_Y = [5.3, 4.0]                                    # bottom of each row (inches)
for j, (fname, sheet, scale, label, cmap) in enumerate(VARS):
    zmax = max(grids[(sheet, t)].values.max() for t, _ in TIERS)
    cticks = MaxNLocator(nbins=4).tick_values(0, zmax)       # colour bar ticks; the scale ends at the last tick
    cticks = cticks[cticks <= cticks[np.searchsorted(cticks, zmax)]]
    vmax = cticks[-1]
    for i, (t, tlab) in enumerate(TIERS):
        Z = grids[(sheet, t)].values.T
        hx = fig.add_axes([COL_X[j], fp(ROW_Y[i]), SIDE / (183 / 25.4), fy(SIDE)])
        pm = hx.pcolormesh(D_edges, W_edges, Z, cmap=cmap, vmin=0, vmax=vmax, shading="flat", rasterized=True)
        lv = [v for v in CONTOURS[(sheet, t)] if Z.min() < v < Z.max()]
        cs = hx.contour(D, W, Z, levels=lv, colors="k", linewidths=0.5)
        hx.clabel(cs, fmt=lambda v: f"{v:,.0f}", fontsize=FONT - 2, inline=True, inline_spacing=2,
                  manual=label_points(cs))
        hx.set_xlim(0, MAX_KM)
        hx.set_ylim(W_edges[0], W_edges[-1])
        hx.set_xticks(DIST_BINS)
        hx.set_yticks([1, 2, 3, 4, 5])
        hx.tick_params(direction="out", labelsize=FONT - 1)
        if i == 0:
            hx.set_xticklabels([])
        else:
            hx.set_xlabel("Downstream distance (km)", fontsize=FONT - 1)
        if j == 0:
            hx.set_ylabel("Buffer width (km)", fontsize=FONT - 1)
        else:
            hx.set_yticklabels([])
        fig.text(COL_X[j] - (0.065 if j == 0 else 0.03), fp(ROW_Y[i] + SIDE + 0.02), "cdefghij"[4 * i + j], fontsize=LETTER,
                 fontweight="bold", va="bottom")
        cax = fig.add_axes([COL_X[j] + SIDE / (183 / 25.4) + 0.01, fp(ROW_Y[i] + 0.15 * SIDE), 0.011,
                            fy(0.7 * SIDE)])
        cb = fig.colorbar(pm, cax=cax, orientation="vertical", ticks=cticks)
        cb.ax.set_yticklabels([f"{v:.0f}" for v in cticks])
        cb.ax.tick_params(labelsize=FONT - 1, length=2, width=0.4)
        cb.outline.set_linewidth(0.4)
        if i == 0:                                    # variable name above the column (instead of a colour bar label)
            fig.text(COL_X[j] + 0.5 * SIDE / (183 / 25.4) + 0.012, fp(ROW_Y[0] + SIDE + 0.04), label, ha="center",
                     va="bottom", fontsize=FONT - 1, linespacing=1.1)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf", dpi=600)
with pd.ExcelWriter(SOURCE_XLSX, engine="openpyxl") as w:
    curve.round(1).to_excel(w, sheet_name="b_river_area", index=False)
    letters = iter("cdefghij")
    for i, (t, _) in enumerate(TIERS):
        for fname, sheet, *_ in VARS:
            grids[(sheet, t)].round(3).to_excel(w, sheet_name=f"{next(letters)}_{sheet}_{t}")
print("written Fig2 |", len(segs), "reaches,", len(plants), "plants")
