"""Build data/gauges.json: CWC river gauges for the 2D flood map (public CWC FFS data only, nothing from WRIS).

Inputs (all CWC Flood Forecasting System, public):
  ~/assam-flood-forecast/data/raw/gauges_ffs_level_assam.csv.gz         hourly levels (type HHS)
  ~/assam-flood-forecast/data/raw/ffs/ffs_stations_assam_all.csv        station locations
  ~/assam-flood-forecast/data/raw/national_gauges/inventory/_cache/ffs_flood_forecast_static.json
                                                                        FFS static list: warning / danger / highest flow level
Output: data/gauges.json
  t0, step_h, n      : levels[] start (2022-04-25 00:00), step in hours (3), length
  days               : radar dates (data/index.json), same order as each station's "dmax"
  stations[]         : code, name, lat, lon, warning, danger, hfl, hfl_date (null = not given by CWC FFS),
                       lv = readings at each 3-hourly step (null = no reading, never interpolated),
                       dmax = that radar day's max reading over all hourly values (null = none)
Stations with no 2022-04-25..09-05 data are skipped and listed in the log.
FFS static carries no river name, so none is output. Missing thresholds stay null; nothing is filled from other sources.
Run: ~/assam-flood-forecast/.venv/bin/python build_gauges.py
"""
import json, os, datetime as dt
import pandas as pd
R = os.path.expanduser("~/assam-flood-forecast/data/raw/")
HERE = os.path.dirname(os.path.abspath(__file__))
A, B = "2022-04-25", "2022-09-06"
dates = json.load(open(HERE + "/data/index.json"))["dates"]
d = pd.read_csv(R + "gauges_ffs_level_assam.csv.gz", usecols=["station", "time", "type", "value"])
d = d[(d.type == "HHS") & (d.time >= A) & (d.time < B)].copy()
d["day"], d["hr"] = d.time.str[:10], d.time.str[11:13].astype(int)
loc = pd.read_csv(R + "ffs/ffs_stations_assam_all.csv").set_index("station")
st = {x["stationCode"]: x for x in json.load(open(R + "national_gauges/inventory/_cache/ffs_flood_forecast_static.json"))}
t0 = dt.datetime.fromisoformat(A); n = (dt.datetime.fromisoformat(B) - t0).days * 8
r2 = lambda v: None if v is None or pd.isna(v) else round(float(v), 2)
out, skipped = [], []
for code in sorted(loc.index):
    g = d[d.station == code]
    if g.empty: skipped.append(code); continue
    lv = [None] * n
    for day, hr, v in zip(g.day, g.hr, g.value):
        if hr % 3 == 0:
            i = ((dt.datetime.fromisoformat(day) - t0).days) * 8 + hr // 3
            if 0 <= i < n: lv[i] = r2(v)
    dm = g.groupby("day").value.max()
    s = st.get(code, {})
    out.append(dict(code=code, name=str(loc.loc[code, "name"]).title(), lat=round(float(loc.loc[code, "lat"]), 4), lon=round(float(loc.loc[code, "lon"]), 4),
                    warning=r2(s.get("warningLevel")), danger=r2(s.get("dangerLevel")), hfl=r2(s.get("highestFlowLevel")), hfl_date=s.get("highestFlowLevelDate"),
                    lv=lv, dmax=[r2(dm.get(x)) for x in dates]))
doc = dict(source="CWC Flood Forecasting System (public). Hourly gauge readings, 3-hourly shown. Thresholds from the CWC FFS public flood-forecast list.",
           t0=A + "T00:00", step_h=3, n=n, days=dates, stations=out)
json.dump(doc, open(HERE + "/data/gauges.json", "w"), separators=(",", ":"))
print(f"{len(out)} stations written, {os.path.getsize(HERE + '/data/gauges.json') / 1024:.0f} KB")
print("skipped (no 2022 data):", ", ".join(skipped) or "none")
print("no danger:", sum(x["danger"] is None for x in out), " no warning:", sum(x["warning"] is None for x in out), " no hfl:", sum(x["hfl"] is None for x in out))
