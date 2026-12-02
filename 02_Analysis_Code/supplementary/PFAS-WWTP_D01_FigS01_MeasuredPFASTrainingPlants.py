"""PFAS-WWTP_D01_FigS01_MeasuredPFASTrainingPlants.py -- Supplementary Fig. 1: measured total PFAS (SigmaPFAS10) in effluent of the 441 training plants.

a  Map of SigmaPFAS10 concentration (ng/L)          b  Map of SigmaPFAS10 mass load (g/day)
c  Mean concentration by state                      d  Mean mass load by state
Input : 01_Data/02_Processed/PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx; 01_Data/03_Reference/us_states_boundaries.geojson
Output: 04_Figures/PFAS-WWTP_FigS01_D01_MeasuredPFASTrainingPlants_v01.png, .pdf; 01_Data/02_Processed/PFAS-WWTP_D01_Processed_FigS01_SourceData_v01.xlsx
        FigS1_source_data.xlsx (state summary for c, d; values of every plant for a, b)
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_FigS01_D01_MeasuredPFASTrainingPlants_v01")             # + .png / .pdf
SOURCE_XLSX = os.path.join(PROC, "PFAS-WWTP_D01_Processed_FigS01_SourceData_v01.xlsx")
TRAIN_XLSX = os.path.join(PROC, "PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx")
STATES_GEOJSON = os.path.join(REF, "us_states_boundaries.geojson")

FONT = 9                 # all text
LETTER = 12              # panel letters a-d
FEW = 5                  # states with fewer plants are marked with *
PANELS = [  # column, axis label, unit, map break points, map colours (light -> dark), decimals of bar labels
    ("Conc_PFAS10_ngL", "Mean ΣPFAS concentration", "ng l$^{-1}$", [10, 20, 40],
     ["#eff3ff", "#bdd7e7", "#6baed6", "#2171b5"], 1),
    ("Load_PFAS10_g_per_day", "Mean ΣPFAS mass load", "g d$^{-1}$", [0.02, 0.1, 0.6],
     ["#feedde", "#fdbe85", "#fd8d3c", "#d94701"], 2),
]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.default": "regular", "font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT,
    "ytick.labelsize": FONT, "legend.fontsize": FONT, "axes.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
    "xtick.major.size": 3, "xtick.minor.size": 1.6, "xtick.major.width": 0.5, "xtick.minor.width": 0.4,
    "pdf.fonttype": 42})


def albers(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area conic projection (degrees -> x, y)."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    return rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))


def round_up(x):
    """Next simple number above x (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9 x 10^k)."""
    grid = np.array([1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10]) * 10 ** np.floor(np.log10(x))
    return float(grid[grid >= x][0])


# ---------------------------------------------------------------- data
df = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
df["x"], df["y"] = albers(df.Longitude, df.Latitude)

polys = []
for f in json.load(open(STATES_GEOJSON, encoding="utf-8"))["features"]:
    if f["properties"]["name"] in ("Alaska", "Hawaii", "Puerto Rico"):
        continue
    g = f["geometry"]
    for part in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
        ring = np.asarray(part[0])
        polys.append(np.column_stack(albers(ring[:, 0], ring[:, 1])))

counts = df.State.value_counts()                      # states ordered by number of plants
states = counts.index.tolist()
means = df.groupby("State")[[p[0] for p in PANELS]].mean().loc[states]

# ---------------------------------------------------------------- figure (183 mm wide)
fig = plt.figure(figsize=(183 / 25.4, 6.3))
map_axes = [fig.add_axes([x, 0.62, 0.47, 0.35]) for x in (0.03, 0.515)]
bar_axes = [fig.add_axes([x, 0.085, 0.37, 0.385]) for x in (0.125, 0.61)]
for k, x in enumerate((0.005, 0.49)):
    fig.text(x, 0.995, "ab"[k], fontsize=LETTER, fontweight="bold", va="top")
    fig.text(x, 0.515, "cd"[k], fontsize=LETTER, fontweight="bold", va="top")

for i, (col, label, unit, breaks, colours, dec) in enumerate(PANELS):
    v = df[col].astype(float).values

    # a, b: maps
    ax = map_axes[i]
    edges = [0] + breaks + [round_up(v.max())]
    cls = np.searchsorted(breaks, v, side="left")     # class k: edges[k] < v <= edges[k+1]
    df[f"Map_class_{col}"] = [f"{edges[k]:g}-{edges[k + 1]:g}" for k in cls]
    ax.add_collection(PolyCollection(polys, facecolor="#efefea", edgecolor="#9a9a9a", linewidth=0.3))
    for k in range(4):                                # higher classes drawn on top
        m = cls == k
        ax.scatter(df.x[m], df.y[m], s=9, c=colours[k], edgecolors="#333333", linewidths=0.25, zorder=2 + k)
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.autoscale_view()
    ax.axis("off")
    handles = [Line2D([], [], marker="s", linestyle="", markersize=FONT, markerfacecolor=colours[k],
                      markeredgecolor="#555555", markeredgewidth=0.4) for k in range(4)]
    ax.legend(handles, [f"{edges[k]:g}–{edges[k + 1]:g} {unit}" for k in range(4)], ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, 0.03), frameon=False, columnspacing=1.6,
              handletextpad=0.4, labelspacing=0.4)

    # c, d: mean by state
    ax = bar_axes[i]
    m = means[col].values
    ax.barh(range(len(states)), m, height=0.7, color=colours[3])
    for k, s in enumerate(states):
        ax.text(m[k] + m.max() * 0.015, k, f"{m[k]:.{dec}f}" + ("*" if counts[s] < FEW else ""), va="center")
    ax.set_ylim(len(states) - 0.5, -0.5)
    ax.set_yticks(range(len(states)))
    ax.set_yticklabels([f"{s} ({counts[s]})" for s in states] if i == 0 else [])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(0, m.max() * 1.28)
    ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlabel(f"{label} ({unit})")

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf")

# ---------------------------------------------------------------- source data
# State summary (panels c and d)
state_table = pd.DataFrame({
    "State": states, "Number of plants": counts.values,
    "Mean ΣPFAS concentration (ng/L)": means[PANELS[0][0]].round(1).values,
    "Median ΣPFAS concentration (ng/L)": df.groupby("State")[PANELS[0][0]].median().loc[states].round(1).values,
    "Mean ΣPFAS mass load (g/day)": means[PANELS[1][0]].round(2).values,
    "Median ΣPFAS mass load (g/day)": df.groupby("State")[PANELS[1][0]].median().loc[states].round(3).values,
    f"Fewer than {FEW} plants": np.where(counts.values < FEW, "Yes", "No")})

cols = ["Source", "ID", "CWNS_ID", "Facility_name_CWNS", "State", "Latitude", "Longitude",
        "Conc_PFAS10_ngL", "Load_PFAS10_g_per_day", "Map_class_Conc_PFAS10_ngL", "Map_class_Load_PFAS10_g_per_day"]
with pd.ExcelWriter(SOURCE_XLSX, engine="openpyxl") as w:
    state_table.to_excel(w, sheet_name="State_summary", index=False)
    df[cols].to_excel(w, sheet_name="Source_data_plants", index=False)
print("written", FIG_STEM + ".png")
