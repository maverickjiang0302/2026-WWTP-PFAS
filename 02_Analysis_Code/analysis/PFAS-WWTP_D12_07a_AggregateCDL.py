"""PFAS-WWTP_D12_07a_AggregateCDL.py -- aggregate the 2025 Cropland Data Layer (30 m) to 300 m cells, by crop class.

Run once on your computer (the CDL file is too large to transfer): pip install rasterio, then run this script.
For every 300 m cell (10 x 10 CDL pixels) the number of 30 m pixels of each agricultural class is stored
(CDL classes 1-61, 66-77, 176 grassland/pasture and 204-254; 100 pixels = 0.09 km2). Non-agricultural classes
(forest, water, developed, wetlands, barren, ...) are dropped. Only cells with agricultural pixels are kept.
Input : 01_Data/01_Raw/PFAS-WWTP_D12_CDL2025/2025_30m_cdls.tif (USDA NASS CroplandCROS, 2025 National CDL, 30 m)
Output: 01_Data/02_Processed/PFAS-WWTP_D12_Processed_CDL2025_300m_AgClasses_v01.npz
        row, col (300 m cell index), cls (CDL class), n (number of 30 m pixels, 1-100), and the grid definition
        (x0, y0 = upper-left corner, cell = 300 m, CRS of the CDL) plus 2,000 check points (cell centre in CDL
        coordinates and in longitude/latitude) for checking the coordinate conversion.
Takes about 15-40 minutes.
"""
import os

import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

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
CDL_TIF = os.path.join(RAW, "PFAS-WWTP_D12_CDL2025", "2025_30m_cdls.tif")
OUT_NPZ = os.path.join(PROC, "PFAS-WWTP_D12_Processed_CDL2025_300m_AgClasses_v01.npz")
F = 10                                   # 10 x 10 pixels of 30 m = one 300 m cell
TILE = 3000                              # pixels per window side (multiple of F)
AG = np.zeros(256, bool)
AG[1:62] = True
AG[66:78] = True
AG[176] = True
AG[204:255] = True

rows, cols, clss, cnts = [], [], [], []
with rasterio.open(CDL_TIF) as src:
    H, W = src.height, src.width
    t = src.transform
    print("CDL", W, "x", H, "pixels, pixel size", t.a, "m, CRS", src.crs)
    for r0 in range(0, H, TILE):
        for c0 in range(0, W, TILE):
            h, w = min(TILE, H - r0), min(TILE, W - c0)
            a = src.read(1, window=Window(c0, r0, w, h))
            ph, pw = -h % F, -w % F
            if ph or pw:
                a = np.pad(a, ((0, ph), (0, pw)))
            hh, ww = a.shape[0] // F, a.shape[1] // F
            cell = (np.arange(hh)[:, None, None, None] * ww + np.arange(ww)[None, None, :, None])
            cell = np.broadcast_to(cell, (hh, F, ww, F)).reshape(a.shape)
            ag = AG[a]
            if not ag.any():
                continue
            code = cell[ag].astype(np.int64) * 256 + a[ag]
            u, n = np.unique(code, return_counts=True)
            cid, cl = u // 256, u % 256
            rows.append((r0 // F + cid // ww).astype(np.uint16))
            cols.append((c0 // F + cid % ww).astype(np.uint16))
            clss.append(cl.astype(np.uint8))
            cnts.append(n.astype(np.uint8))
        print(f"rows {r0:,}-{r0 + h:,} of {H:,} done")
    crs = src.crs.to_string()

row, col = np.concatenate(rows), np.concatenate(cols)
cls, cnt = np.concatenate(clss), np.concatenate(cnts)
x0, y0, cell = t.c, t.f, t.a * F
rng = np.random.default_rng(42)
k = rng.choice(len(row), 2000, replace=False)
cx, cy = x0 + (col[k] + 0.5) * cell, y0 - (row[k] + 0.5) * cell
lon, lat = transform(crs, "EPSG:4326", cx.tolist(), cy.tolist())
np.savez_compressed(OUT_NPZ, row=row, col=col, cls=cls, n=cnt, x0=x0, y0=y0, cell=cell, crs=crs,
                    check_x=cx, check_y=cy, check_lon=np.array(lon), check_lat=np.array(lat))
print(f"written {OUT_NPZ}: {len(row):,} cell-class records, {cnt.sum() * 900 / 1e6:,.0f} km2 agricultural land")
