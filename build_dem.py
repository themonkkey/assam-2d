"""Terrain tiles for the 3D tilt of the state map (index.html, MapLibre raster-dem, Terrarium encoding, 512 px, XYZ Web Mercator).
Source: FABDEM v1.2 (bare earth, 1 arc-second) 1-degree tiles for 90-97 E, 24-29 N; Copernicus GLO-30 for the 89 E column (FABDEM tile missing there).
True heights, rounded to 1 m. Zooms 5-10 (z10 at 512 px is ~69 m per pixel at Assam's latitude; the map over-zooms beyond).
  data/dem/<z>/<x>/<y>.png        python build_dem.py      (run with ~/assam-3d/.venv-geo: rasterio)"""
import os, glob, math
import numpy as np, rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from PIL import Image

RAW = "/Volumes/EILA/PIF/assam-3d/raw/dem"; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dem")
W, S, E, N = 89.45, 23.85, 96.3, 28.25                                        # map bounds (89.67-96.06 E, 24.10-28.01 N) plus a margin for tilted views
fs = sorted(f for f in glob.glob(os.path.join(RAW, "fab_*.tif")) if not os.path.basename(f).startswith("._"))
fs += sorted(f for f in glob.glob(os.path.join(RAW, "glo_*E089.tif")) if not os.path.basename(f).startswith("._"))
src = [rasterio.open(f) for f in fs]
R = 1 / 1800                                                                    # 2 arc-seconds (~60 m): finer than z10 needs
mos, tr = merge(src, bounds=(W, S, E, N), res=R, resampling=Resampling.average, nodata=-9999)
mos = mos[0].astype(np.float32); mos[mos < -500] = np.nan
print("mosaic", mos.shape, "min", np.nanmin(mos), "max", np.nanmax(mos), "nan", float(np.isnan(mos).mean()), flush=True)
# no data (outside the 1-degree tiles, south of 24 N / west of 89 E): nearest real height, then the edge extended 1.8 degrees (past the map limits), so tilted views
# never show a cliff down to sea level at the data edge (it is outside Assam and outside the photo; shown as graphite)
from scipy import ndimage
ii = ndimage.distance_transform_edt(np.isnan(mos), return_distances=False, return_indices=True); mos = mos[tuple(ii)]
P = int(1.8 / R); mos = np.pad(mos, P, mode="edge"); tr = rasterio.Affine(tr.a, tr.b, tr.c - P * R, tr.d, tr.e, tr.f + P * R)
M = 20037508.342789244
def tile_bounds(x, y, z):
    s = 2 * M / 2 ** z; return -M + x * s, M - (y + 1) * s, -M + (x + 1) * s, M - y * s
def lon2x(lon, z): return int((lon + 180) / 360 * 2 ** z)
def lat2y(lat, z): r = math.radians(lat); return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2 ** z)
n = 0
for z in range(5, 11):
    for x in range(lon2x(W, z), lon2x(E, z) + 1):
        for y in range(lat2y(N, z), lat2y(S, z) + 1):
            b = tile_bounds(x, y, z); dst = np.zeros((512, 512), np.float32)
            reproject(mos, dst, src_transform=tr, src_crs="EPSG:4326", dst_transform=from_bounds(*b, 512, 512), dst_crs="EPSG:3857",
                      resampling=Resampling.average if z < 9 else Resampling.bilinear, src_nodata=None)
            v = np.round(dst) + 32768                                           # Terrarium: h = R*256 + G + B/256 - 32768
            rgb = np.stack([v // 256, v % 256, np.zeros_like(v)], -1).astype(np.uint8)
            os.makedirs(os.path.join(OUT, str(z), str(x)), exist_ok=True)
            Image.fromarray(rgb).save(os.path.join(OUT, str(z), str(x), f"{y}.png"), optimize=True); n += 1
    print("z", z, "tiles so far", n, flush=True)
