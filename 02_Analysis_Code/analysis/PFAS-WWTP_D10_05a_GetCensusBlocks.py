"""PFAS-WWTP_D10_05a_GetCensusBlocks.py -- download 2020 Census block population and location for the contiguous U.S. + DC.

Run once on a computer with internet access (about 2-4 GB is downloaded; each zip is deleted after use).
Source: U.S. Census Bureau, TIGER/Line Shapefiles 2020, TABBLOCK20 (one zip per state), which carry for every 2020 Census
block its GEOID (15 digits; the first 12 digits are the block group GEOID used by the ACS), the 2020 Census population
(POP20), the internal point (INTPTLAT20, INTPTLON20) and the land area (ALAND20, m2).
https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/
Only the attribute table (.dbf) of each zip is read; blocks with zero population are dropped.
The script can be stopped and restarted: states already done are skipped.

Output: 01_Data/01_Raw/PFAS-WWTP_D10_Census/Census blocks/blocks_<state FIPS>.csv (one per state) and
        01_Data/02_Processed/PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv (all states: GEOID, STATEFP, POP20, LAT, LON, ALAND_KM2)
Only the Python standard library, numpy and pandas are needed.
"""
import io
import os
import struct
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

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
OUT_DIR = os.path.join(RAW, "PFAS-WWTP_D10_Census", "Census blocks")   # raw downloads, one csv per state
OUT_ALL = os.path.join(PROC, "PFAS-WWTP_D10_Processed_CensusBlocks2020_v01.csv")
URL = "https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_{}_tabblock20.zip"
STATES = ["01", "04", "05", "06", "08", "09", "10", "11", "12", "13", "16", "17", "18", "19", "20", "21", "22", "23", "24",
          "25", "26", "27", "28", "29", "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "44",
          "45", "46", "47", "48", "49", "50", "51", "53", "54", "55", "56"]      # 48 contiguous states + DC
FIELDS = ["GEOID20", "POP20", "INTPTLAT20", "INTPTLON20", "ALAND20"]


def read_dbf(data, fields):
    """Selected columns of a dBASE (.dbf) file given as bytes."""
    n_rec, head_len, rec_len = struct.unpack("<IHH", data[4:12])
    cols, pos, off = {}, 1, 32                                     # first byte of each record = deletion flag
    while data[off] != 0x0D:
        name = data[off:off + 11].split(b"\x00")[0].decode()
        width = data[off + 16]
        cols[name] = (pos, width)
        pos += width
        off += 32
    rows = np.frombuffer(data, dtype=np.uint8, count=n_rec * rec_len, offset=head_len).reshape(n_rec, rec_len)
    out = {}
    for f in fields:
        start, width = cols[f]
        out[f] = pd.Series(rows[:, start:start + width].copy().view(f"S{width}").ravel()).str.decode("latin-1").str.strip()
    return pd.DataFrame(out)


os.makedirs(OUT_DIR, exist_ok=True)
for fips in STATES:
    out_csv = os.path.join(OUT_DIR, f"blocks_{fips}.csv")
    if os.path.exists(out_csv):
        print(fips, "already done")
        continue
    for attempt in range(3):
        try:
            req = urllib.request.Request(URL.format(fips), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                zbytes = r.read()
            break
        except Exception as e:                                        # retry on network errors
            print(fips, "download failed:", e, "- retrying")
            time.sleep(10)
    else:
        raise RuntimeError(f"could not download state {fips}")
    with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
        dbf_name = [n for n in z.namelist() if n.lower().endswith(".dbf")][0]
        t = read_dbf(z.read(dbf_name), FIELDS)
    t = pd.DataFrame({"GEOID": t.GEOID20, "STATEFP": fips, "POP20": t.POP20.astype(int),
                      "LAT": t.INTPTLAT20.astype(float), "LON": t.INTPTLON20.astype(float),
                      "ALAND_KM2": (t.ALAND20.astype(float) / 1e6).round(4)})
    t = t[t.POP20 > 0]
    t.to_csv(out_csv, index=False)
    print(fips, f"{len(t):,} populated blocks, {t.POP20.sum():,} people")

allb = pd.concat([pd.read_csv(os.path.join(OUT_DIR, f"blocks_{s}.csv"), dtype={"GEOID": str, "STATEFP": str})
                  for s in STATES])
allb.to_csv(OUT_ALL, index=False)
print(f"written {os.path.basename(OUT_ALL)}: {len(allb):,} blocks, {allb.POP20.sum():,} people")
