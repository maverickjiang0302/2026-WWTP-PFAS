"""PFAS-WWTP_D01_Fig01_NationalPredictionProbability.py -- Fig. 1: predicted probability of high effluent PFAS for the 15,555 U.S. wastewater treatment plants, and state summaries.

a  Concentration, ΣPFAS (> 25 ng/L)      b  Concentration, PFOA (> 6 ng/L)
c  Load, ΣPFAS (> 0.25 g/day)            d  Load, PFOA (> 0.05 g/day)
e  Plants per state predicted high (predicted probability >= 0.5): number of plants (rows 1-4, blue = concentration, orange = load)
   and percentage of plants (rows 5-8, green = concentration, purple = load); rows in each block: ΣPFAS, PFOA, ΣPFAS, PFOA
Input : 01_Data/02_Processed/PFAS-WWTP_D01_Processed_NationalPredictions_v02.xlsx (sheet Predictions, from PFAS-WWTP_D01_03_NationalPrediction.py); 01_Data/03_Reference/us_states_boundaries.geojson
Output: 04_Figures/PFAS-WWTP_Fig01_D01_NationalPredictionProbability_v03.png, .pdf; 01_Data/02_Processed/PFAS-WWTP_D01_Processed_Fig01_SourceData_v03.xlsx
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap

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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_Fig01_D01_NationalPredictionProbability_v03")             # + .png / .pdf
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_Fig01_SourceData_v03.xlsx")
PRED_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_NationalPredictions_v02.xlsx")
STATES_GEOJSON = os.path.join(REF, "us_states_boundaries.geojson")
FONT, LETTER = 9, 12
MODELS = [  # short name, row label in e and f, family
    ("Conc_PFAS10", "ΣPFAS", "conc"), ("Conc_PFOA", "PFOA", "conc"), ("Load_PFAS10", "ΣPFAS", "load"), ("Load_PFOA", "PFOA", "load")]
MAP_CMAP = {"conc": "Blues", "load": "Oranges"}
COUNT_BINS = {"conc": [0, 10, 50, 100, 200, 400, 900], "load": [0, 10, 25, 50, 100, 200, 300]}
COUNT_CMAP = {"conc": "Blues", "load": "Oranges"}
SHARE_BINS = [0, 5, 10, 25, 50, 75, 100]
SHARE_CMAP = {"conc": "Greens", "load": "Purples"}
STATE_NAMES = {"AL": "Alabama", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado", "CT": "Connecticut",
               "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia", "ID": "Idaho", "IL": "Illinois",
               "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
               "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
               "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
               "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
               "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
               "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": FONT, "axes.linewidth": 0.5, "pdf.fonttype": 42})


def discrete(cmap_name, bins):
    colours = plt.get_cmap(cmap_name)(np.linspace(0.08, 1.0, len(bins) - 1))
    return ListedColormap(colours), BoundaryNorm(bins, len(bins) - 1)


def albers(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area conic projection (degrees -> x, y), as in Fig. S1."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    return rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))

# ---------------------------------------------------------------- data
pred = pd.read_excel(PRED_XLSX, sheet_name="Predictions")
for _m in ("Conc_PFAS10", "Conc_PFOA", "Load_PFAS10", "Load_PFOA"):       # high class: predicted probability of at least 0.5
    pred[f"Class_{_m}"] = (pred[f"P_high_{_m}"] >= 0.5).map({True: "High", False: "Low"})
pred["State_name"] = pred.State.map(STATE_NAMES)
states = sorted(pred.State_name.dropna().unique())
n_state = pred.groupby("State_name").size().reindex(states)
count = pd.DataFrame({m: pred[pred[f"Class_{m}"] == "High"].groupby("State_name").size().reindex(states, fill_value=0)
                      for m, *_ in MODELS})
share = 100 * count.div(n_state, axis=0)

polys = []
for f in json.load(open(STATES_GEOJSON, encoding="utf-8"))["features"]:
    if f["properties"]["name"] in ("Alaska", "Hawaii", "Puerto Rico"):
        continue
    g = f["geometry"]
    for part in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
        ring = np.asarray(part[0])
        polys.append(np.column_stack(albers(ring[:, 0], ring[:, 1])))

allxy = np.vstack(polys)                                  # map extent of the contiguous U.S. (projected)
PAD = 0.01 * (allxy[:, 0].max() - allxy[:, 0].min())
XLIM = (allxy[:, 0].min() - PAD, allxy[:, 0].max() + PAD)
YLIM = (allxy[:, 1].min() - PAD, allxy[:, 1].max() + PAD)
pred["x"], pred["y"] = albers(pred.Longitude, pred.Latitude)

# ---------------------------------------------------------------- layout (183 mm wide)
W_IN = 183 / 25.4                                                  # layout in inches, converted to figure fractions
ASPECT = (XLIM[1] - XLIM[0]) / (YLIM[1] - YLIM[0])                 # map axes sized to the map extent (no white margin)
MAP_W_IN = 2.95
MAP_H_IN = MAP_W_IN / ASPECT
HEAT_X, HEAT_W = 0.075, 0.9                                        # square cells: 8 rows x 49 states
HEAT_B_IN, HEAT_H_IN = 1.24, HEAT_W * W_IN / 49 * 8
ROW_C_IN = HEAT_B_IN + 1.62 * HEAT_H_IN + 0.22                     # bottom of maps c, d (above letter e)
ROW_A_IN = ROW_C_IN + MAP_H_IN + 0.30                              # bottom of maps a, b
H_IN = ROW_A_IN + MAP_H_IN + 0.28
LETTER_X = HEAT_X - 0.075 * HEAT_W                                 # letters a, c and e share one left edge
fig = plt.figure(figsize=(W_IN, H_IN))
fx, fy = (lambda v: v / W_IN), (lambda v: v / H_IN)
MAP_X_IN = [0.22, 0.22 + MAP_W_IN + 0.12]
map_pos = [(fx(MAP_X_IN[0]), fy(ROW_A_IN)), (fx(MAP_X_IN[1]), fy(ROW_A_IN)),
           (fx(MAP_X_IN[0]), fy(ROW_C_IN)), (fx(MAP_X_IN[1]), fy(ROW_C_IN))]
map_axes = [fig.add_axes([x, y, fx(MAP_W_IN), fy(MAP_H_IN)]) for x, y in map_pos]
CB_X = fx(MAP_X_IN[1] + MAP_W_IN + 0.12)
cbar_axes = {"conc": fig.add_axes([CB_X, fy(ROW_A_IN + 0.1 * MAP_H_IN), fx(0.11), fy(0.8 * MAP_H_IN)]),
             "load": fig.add_axes([CB_X, fy(ROW_C_IN + 0.1 * MAP_H_IN), fx(0.11), fy(0.8 * MAP_H_IN)])}
heat_ax = fig.add_axes([HEAT_X, fy(HEAT_B_IN), HEAT_W, fy(HEAT_H_IN)])

# ---------------------------------------------------------------- a-d maps
for ax, letter, (m, label, fam) in zip(map_axes, "abcd", MODELS):
    ax.add_collection(PolyCollection(polys, facecolor="#efefea", edgecolor="#9a9a9a", linewidth=0.3, zorder=0))
    p = pred[f"P_high_{m}"].values
    order = np.argsort(p)                                         # high probabilities drawn on top
    sc = ax.scatter(pred.x.values[order], pred.y.values[order], c=p[order], s=1.0, cmap=MAP_CMAP[fam],
                    vmin=0, vmax=1, linewidths=0, rasterized=True)
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.set_aspect("equal")
    ax.axis("off")
    x0 = LETTER_X if letter in "ac" else ax.get_position().x0 - 0.01
    fig.text(x0, ax.get_position().y1 + fy(0.02), letter, fontsize=LETTER, fontweight="bold", va="bottom")
    if letter in "bd":
        cb = fig.colorbar(sc, cax=cbar_axes[fam], ticks=[0, 0.25, 0.5, 0.75, 1])
        cb.ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
        cb.set_label("Probability")
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(width=0.4, length=2)


# ---------------------------------------------------------------- e: state heat map, 8 rows (rows 1-4 number of plants, rows 5-8 percentage)
ROWS = ([("count", m, lab, fam) for m, lab, fam in MODELS] + [("share", m, lab, fam) for m, lab, fam in MODELS])
SCALES = {("count", "conc"): (COUNT_BINS["conc"], COUNT_CMAP["conc"], "Number of plants, concentration models"),
          ("count", "load"): (COUNT_BINS["load"], COUNT_CMAP["load"], "Number of plants, load models"),
          ("share", "conc"): (SHARE_BINS, SHARE_CMAP["conc"], "Percentage of plants (%), concentration models"),
          ("share", "load"): (SHARE_BINS, SHARE_CMAP["load"], "Percentage of plants (%), load models")}
ax = heat_ax
for i, (kind, m, lab, fam) in enumerate(ROWS):
    bins, cmap_name, _ = SCALES[(kind, fam)]
    cmap, norm = discrete(cmap_name, bins)
    values = (count if kind == "count" else share)[[m]].T.values
    ax.pcolormesh(np.arange(len(states) + 1), [i, i + 1], values, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.5)
ax.axhline(4, color="black", linewidth=0.8)                      # separates counts (top) from percentages (bottom)
ax.set_xlim(0, len(states))
ax.set_ylim(len(ROWS), 0)
ax.set_yticks(np.arange(len(ROWS)) + 0.5)
ax.set_yticklabels([lab for _, _, lab, _ in ROWS])
ax.tick_params(length=0, pad=2)
ax.set_xticks(np.arange(len(states)) + 0.5)
ax.set_xticklabels(states, rotation=90)
for sp in ax.spines.values():
    sp.set_linewidth(0.5)
    sp.set_color("#999999")
ax.set_aspect("equal")
ax.text(-0.075, 1.62, "e", transform=ax.transAxes, fontsize=LETTER, fontweight="bold", va="bottom")
# four discrete colour keys above the heat map (2 x 2)
for (kind, fam), (x0, y0) in zip([("count", "conc"), ("count", "load"), ("share", "conc"), ("share", "load")],
                                 [(0.0, 1.43), (0.5, 1.43), (0.0, 1.13), (0.5, 1.13)]):
    bins, cmap_name, title = SCALES[(kind, fam)]
    cmap, norm = discrete(cmap_name, bins)
    key = ax.inset_axes([x0 + 0.24, y0, 0.22, 0.085])
    key.pcolormesh(np.arange(len(bins)), [0, 1], np.array([bins[:-1]]) + 1e-9, cmap=cmap, norm=norm,
                   edgecolors="white", linewidth=0.8)
    key.set_xticks(np.arange(len(bins)))
    key.set_xticklabels([f"{b:g}" for b in bins])
    key.set_yticks([])
    key.tick_params(length=0, pad=1, labelsize=FONT - 1.5)
    for sp in key.spines.values():
        sp.set_visible(False)
    key.text(-0.06, 0.0, title.replace(", ", "\n"), transform=key.transAxes, ha="right", va="center", fontsize=FONT - 1.5)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf", dpi=600)

# ---------------------------------------------------------------- source data
names = {"Conc_PFAS10": "Concentration ΣPFAS (> 25 ng/L)", "Conc_PFOA": "Concentration PFOA (> 6 ng/L)",
         "Load_PFAS10": "Load ΣPFAS (> 0.25 g/day)", "Load_PFOA": "Load PFOA (> 0.05 g/day)"}
with pd.ExcelWriter(SOURCE_XLSX, engine="openpyxl") as w:
    pred[["CWNS_ID", "Facility_name_CWNS", "State", "Latitude", "Longitude"] + [f"P_high_{m}" for m, *_ in MODELS]].to_excel(
        w, sheet_name="Panels_a_d", index=False)
    count.rename(columns=names).assign(Plants=n_state).to_excel(w, sheet_name="Panel_e_number")
    share.round(1).rename(columns=names).assign(Plants=n_state).to_excel(w, sheet_name="Panel_e_percent")
print("written", FIG_STEM + ".png")
