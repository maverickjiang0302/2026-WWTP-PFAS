"""PFAS-WWTP_D02_FigS09_PlantCharacteristics.py -- Supplementary Fig. 9: wastewater treatment plant characteristics of the 15,459 plants (contiguous U.S.).

a  Wastewater treatment level      b  Disinfection status      c  Effluent destination      d  Wastewater flow (CWNS design flow)
Missing categories are filled with the most common category of the 441 training plants, as in the models.
Input : 01_Data/02_Processed/PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx, Training_data_EPA_CA.xlsx; 01_Data/03_Reference/us_states_boundaries.geojson
Output: 04_Figures/PFAS-WWTP_FigS09_D02_PlantCharacteristics_v02.png, .pdf
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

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
FIG_STEM = os.path.join(FIGS, "PFAS-WWTP_FigS09_D02_PlantCharacteristics_v02")             # + .png / .pdf
NAT_XLSX = os.path.join(PROC, "PFAS-WWTP_D02-D06_Processed_National_Predictor_Table_v04.xlsx")
TRAIN_XLSX = os.path.join(PROC, "PFAS-WWTP_D01-D07_Processed_TrainingData_v01.xlsx")
STATES_GEOJSON = os.path.join(REF, "us_states_boundaries.geojson")
FONT, LETTER = 9, 12
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": FONT,
                     "axes.linewidth": 0.5, "pdf.fonttype": 42})

def albers(lon, lat, lon0=-96.0, lat0=23.0, p1=29.5, p2=45.5):
    """Albers equal-area conic projection (degrees -> x, y), as in Supplementary Fig. 1."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0, p1, p2 = map(np.radians, (lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    return rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))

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
nat = pd.read_excel(NAT_XLSX, sheet_name="Predictors_all_plants")
# data screening as in step 03: plants with a missing CWNS design flow, or a design flow below 20 gallons per person served per day, are not analysed
nat = nat[~(nat.Design_flow_CWNS_MGD.isna() | ((nat.Population_served_2020 > 0) & (nat.Design_flow_CWNS_MGD * 1e6 / nat.Population_served_2020 < 20)))].reset_index(drop=True)
nat["x"], nat["y"] = albers(nat.Longitude, nat.Latitude)


def base_map(ax, letter, title):
    ax.add_collection(PolyCollection(polys, facecolor="#efefea", edgecolor="#9a9a9a", linewidth=0.3, zorder=0))
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.0, 1.06, letter, transform=ax.transAxes, fontsize=LETTER, fontweight="bold", va="center")
    ax.text(0.07, 1.06, title, transform=ax.transAxes, fontsize=FONT, va="center")


def continuous(ax, fig, col, cmap, label, log):
    v = nat[col].astype(float)
    if log:
        lo, hi = np.nanpercentile(v[v > 0], [1, 99])
        norm = LogNorm(lo, hi)
        c = v.clip(lo, hi)
    else:
        lo, hi = 0, np.nanpercentile(v, 99)
        norm = matplotlib.colors.Normalize(lo, hi)
        c = v.clip(lo, hi)
    order = np.argsort(v.fillna(0).values)                         # larger values drawn on top
    sc = ax.scatter(nat.x.values[order], nat.y.values[order], c=c.values[order], s=1.5, cmap=cmap,
                    norm=norm, linewidths=0, alpha=0.9, rasterized=True)
    extend = "both" if log else ("max" if hi < v.max() else "neither")
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, aspect=25, shrink=0.8, extend=extend)
    if log:
        cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:,.0f}" if t >= 1 else f"{t:g}"))
    cb.set_label(label, fontsize=FONT - 1)
    cb.ax.tick_params(labelsize=FONT - 1, width=0.4)
    cb.outline.set_linewidth(0.4)


def categorical(ax, col, cats, fill, ncol=2):
    v = nat[col].fillna(fill)
    handles = []
    for value, (label, colour) in sorted(cats.items(), key=lambda kv: -(v == kv[0]).sum()):
        m = (v == value).values
        ax.scatter(nat.x[m], nat.y[m], s=1.5, c=colour, linewidths=0, alpha=0.9, rasterized=True)
        handles.append(plt.Line2D([], [], marker="o", linestyle="", markersize=4, color=colour, label=f"{label}: {m.sum():,} plants"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=ncol, frameon=False, fontsize=FONT - 1.5,
              handletextpad=0.1, columnspacing=1.0)

train = pd.read_excel(TRAIN_XLSX, sheet_name="Training_data")
fig = plt.figure(figsize=(183 / 25.4, 6.0))
axes = [fig.add_axes([0.02, 0.57, 0.45, 0.37]), fig.add_axes([0.52, 0.57, 0.45, 0.37]),
        fig.add_axes([0.02, 0.10, 0.45, 0.37]), fig.add_axes([0.52, 0.10, 0.45, 0.37])]
for ax, letter, (col, title, cats) in zip(axes, "abc", [
        ("Effluent_treatment_level", "Wastewater treatment level",
         {"Advanced": ("Advanced", "#0072B2"), "Secondary": ("Secondary", "#E69F00"), "Primary": ("Primary", "#CC79A7")}),
        ("Disinfection_any", "Disinfection status", {"Yes": ("Disinfected", "#0072B2"), "No": ("Not disinfected", "#E69F00")}),
        ("Is_upstream_conveyance_plant", "Effluent destination",
         {"No": ("No reported transfer", "#A6CEE3"), "Yes": ("Another facility or system", "#D55E00")})]):
    base_map(ax, letter, title)
    categorical(ax, col, cats, train[col].mode().iloc[0], ncol=1 if col == "Is_upstream_conveyance_plant" else 2)
base_map(axes[3], "d", "Wastewater flow")
continuous(axes[3], fig, "Design_flow_CWNS_MGD", "viridis", "Million gallons per day (log scale)", log=True)

os.makedirs(FIGS, exist_ok=True)
fig.savefig(FIG_STEM + ".png", dpi=600)
fig.savefig(FIG_STEM + ".pdf", dpi=600)
print("written FigS9")
